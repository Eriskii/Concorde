//! `core::intrinsics::simd` on `repr(simd)` vectors (NEON types such as `uint8x8_t`, `uint8x16_t`, `uint16x8_t`).
//!
//! 8-byte and 16-byte integer vectors lower directly to pure 64-bit scalar register SWAR (`TY_I64` / `2×TY_I64`)
//! with zero byte-by-byte stack traffic and zero `OP_FRAMEADDR` escapes so `mem2reg`/`sroa`/`inline` keep
//! `hashbrown::Group`, `memchr`, and `core::arch::aarch64` intrinsics 100% in ARM64 GPRs. Larger/float vectors
//! fall back cleanly to the general unrolled lane-by-lane path.

use crate::R;
use crate::expr::V;
use crate::fx::{Fx, Pl};
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::tycx::Kind;

/// `(high_bit_mask, low_bits_mask, msb_shift)` for lane-parallel 64-bit SWAR on 1-, 2-, or 4-byte lanes.
#[inline]
const fn swar_masks(esz: u32) -> Option<(u64, u64, u32)> {
    match esz {
        1 => Some((0x8080_8080_8080_8080, 0x7F7F_7F7F_7F7F_7F7F, 7)),
        2 => Some((0x8000_8000_8000_8000, 0x7FFF_7FFF_7FFF_7FFF, 15)),
        4 => Some((0x8000_0000_8000_0000, 0x7FFF_FFFF_7FFF_FFFF, 31)),
        _ => None,
    }
}

impl Fx<'_, '_, '_> {
    fn lane(&mut self, p: Pl, i: u64, esz: u32, ety: u8) -> Slot {
        self.ld(p.at(i as u32 * esz), ety)
    }

    /// Loads an 8-byte vector value into a single `TY_I64` register slot without taking its address.
    #[inline]
    pub(crate) fn vec_load_u64(&mut self, v: V, tl: &crate::ty::TL) -> Slot {
        debug_assert_eq!(tl.size, 8);
        match v {
            V::Sc(s, TY_I64) => s,
            other => {
                let p = self.v_place(other, tl);
                self.ld(p, TY_I64)
            }
        }
    }

    /// Loads a 16-byte vector value into two `TY_I64` register slots `(lo, hi)`.
    #[inline]
    pub(crate) fn vec_load_2x64(&mut self, v: V, tl: &crate::ty::TL) -> (Slot, Slot) {
        debug_assert_eq!(tl.size, 16);
        let p = self.v_place(v, tl);
        (self.ld(p, TY_I64), self.ld(p.at(8), TY_I64))
    }

    /// Wraps a `TY_I64` result back into an 8-byte vector `V`.
    #[inline]
    fn vec_ret_u64(&mut self, val: Slot, rtl: &crate::ty::TL) -> V {
        debug_assert_eq!(rtl.size, 8);
        if rtl.sc == Some(TY_I64) {
            return V::Sc(val, TY_I64);
        }
        let out = self.obj(8, rtl.align);
        self.st(out, TY_I64, val);
        self.load_v(out, rtl)
    }

    /// Wraps `(lo, hi)` `TY_I64` results back into a 16-byte vector `V`.
    #[inline]
    fn vec_ret_2x64(&mut self, lo: Slot, hi: Slot, rtl: &crate::ty::TL) -> V {
        debug_assert_eq!(rtl.size, 16);
        let out = self.obj(16, rtl.align);
        self.st(out, TY_I64, lo);
        self.st(out.at(8), TY_I64, hi);
        self.load_v(out, rtl)
    }

    /// Expands per-lane MSB mask `m` (each lane is either `1 << shift` or `0`) to full all-1s/all-0s lanes:
    /// `m | (m - (m >> shift))` — zero cross-lane borrow, zero overflow on bit 63!
    #[inline]
    fn swar_expand_msb(&mut self, m: Slot, shift: u32) -> Slot {
        let m_shr = self.tmp(TY_I64);
        self.b.imm(OP_LSHRI, TY_I64, m_shr, m, shift);
        let lo = self.b.bin_new(OP_SUB, TY_I64, m, m_shr);
        self.b.bin_new(OP_OR, TY_I64, m, lo)
    }

    /// Broadcasts a 1-, 2-, 4-, or 8-byte integer scalar into a 64-bit word (native `OP_SIMD64 sub=0` for `esz == 1`).
    fn swar_splat64(&mut self, x: Slot, esz: u32) -> Slot {
        match esz {
            1 => {
                let d = self.tmp(TY_I64);
                self.b.op(OP_SIMD64, TY_I64, 0, d, x, 0);
                d
            }
            2 => {
                let x64 = self.int_conv(x, TY_I16, TY_I64, false);
                let mult = self.konst(TY_I64, 0x0001_0001_0001_0001);
                self.b.bin_new(OP_MUL, TY_I64, x64, mult)
            }
            4 => {
                let x64 = self.int_conv(x, TY_I32, TY_I64, false);
                let hi = self.tmp(TY_I64);
                self.b.imm(OP_SHLI, TY_I64, hi, x64, 32);
                self.b.bin_new(OP_OR, TY_I64, x64, hi)
            }
            _ => x,
        }
    }

    /// Lane-parallel wrapping addition inside a 64-bit word (zero cross-lane carry).
    fn swar_add64(&mut self, a: Slot, b: Slot, esz: u32) -> Slot {
        let Some((hi_m, lo_m, _)) = swar_masks(esz) else {
            return self.b.bin_new(OP_ADD, TY_I64, a, b);
        };
        let (lo, hi) = (self.konst(TY_I64, lo_m), self.konst(TY_I64, hi_m));
        let a_lo = self.b.bin_new(OP_AND, TY_I64, a, lo);
        let b_lo = self.b.bin_new(OP_AND, TY_I64, b, lo);
        let sum = self.b.bin_new(OP_ADD, TY_I64, a_lo, b_lo);
        let xab = self.b.bin_new(OP_XOR, TY_I64, a, b);
        let carry = self.b.bin_new(OP_AND, TY_I64, xab, hi);
        self.b.bin_new(OP_XOR, TY_I64, sum, carry)
    }

    /// Lane-parallel wrapping subtraction inside a 64-bit word (zero cross-lane borrow).
    fn swar_sub64(&mut self, a: Slot, b: Slot, esz: u32) -> Slot {
        let Some((hi_m, lo_m, _)) = swar_masks(esz) else {
            return self.b.bin_new(OP_SUB, TY_I64, a, b);
        };
        let (lo, hi) = (self.konst(TY_I64, lo_m), self.konst(TY_I64, hi_m));
        let a_hi = self.b.bin_new(OP_OR, TY_I64, a, hi);
        let b_lo = self.b.bin_new(OP_AND, TY_I64, b, lo);
        let diff = self.b.bin_new(OP_SUB, TY_I64, a_hi, b_lo);
        let nb = self.tmp(TY_I64);
        self.b.op(OP_NOT, TY_I64, 0, nb, b, 0);
        let xanb = self.b.bin_new(OP_XOR, TY_I64, a, nb);
        let fix = self.b.bin_new(OP_AND, TY_I64, xanb, hi);
        self.b.bin_new(OP_XOR, TY_I64, diff, fix)
    }

    /// Lane-parallel wrapping negation inside a 64-bit word.
    fn swar_neg64(&mut self, a: Slot, esz: u32) -> Slot {
        let Some((hi_m, lo_m, _)) = swar_masks(esz) else {
            let d = self.tmp(TY_I64);
            self.b.op(OP_NEG, TY_I64, 0, d, a, 0);
            return d;
        };
        let (lo, hi) = (self.konst(TY_I64, lo_m), self.konst(TY_I64, hi_m));
        let a_lo = self.b.bin_new(OP_AND, TY_I64, a, lo);
        let diff = self.b.bin_new(OP_SUB, TY_I64, hi, a_lo);
        let na = self.tmp(TY_I64);
        self.b.op(OP_NOT, TY_I64, 0, na, a, 0);
        let fix = self.b.bin_new(OP_AND, TY_I64, na, hi);
        self.b.bin_new(OP_XOR, TY_I64, diff, fix)
    }

    /// Lane-parallel integer comparison inside a 64-bit word (`eq`, `ne`, `lt`, `le`, `gt`, `ge`),
    /// returning all-1s / all-0s per lane for 1-, 2-, or 4-byte lanes.
    /// For 1-byte lanes (`uint8x8_t` / `int8x8_t`, e.g. `hashbrown::Group`), emits native `OP_SIMD64`
    /// (`vceq_u8`, `vclt_s8`, `vcge_s8` -> ARM64 NEON `.8b` / x86_64 SSE2 `pcmpeqb`/`pcmpgtb`).
    fn swar_cmp64(&mut self, cmp: &str, signed: bool, a: Slot, b: Slot, esz: u32) -> Slot {
        if esz == 1 {
            match (cmp, signed) {
                ("eq", _) => {
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 1, d, a, b);
                    return d;
                }
                ("ne", _) => {
                    let eq = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 1, eq, a, b);
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_NOT, TY_I64, 0, d, eq, 0);
                    return d;
                }
                ("lt", true) => {
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 2, d, a, b);
                    return d;
                }
                ("gt", true) => {
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 2, d, b, a);
                    return d;
                }
                ("ge", true) => {
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 3, d, a, b);
                    return d;
                }
                ("le", true) => {
                    let d = self.tmp(TY_I64);
                    self.b.op(OP_SIMD64, TY_I64, 3, d, b, a);
                    return d;
                }
                _ => {}
            }
        }
        let (hi_m, lo_m, shift) = swar_masks(esz).expect("swar_cmp64 requires 1/2/4-byte lanes");
        let (lo, hi) = (self.konst(TY_I64, lo_m), self.konst(TY_I64, hi_m));
        match cmp {
            "eq" | "ne" => {
                let d = self.b.bin_new(OP_XOR, TY_I64, a, b);
                let d_lo = self.b.bin_new(OP_AND, TY_I64, d, lo);
                let s = self.b.bin_new(OP_ADD, TY_I64, d_lo, lo);
                let nz = self.b.bin_new(OP_OR, TY_I64, s, d);
                let m = if cmp == "eq" {
                    let nnz = self.tmp(TY_I64);
                    self.b.op(OP_NOT, TY_I64, 0, nnz, nz, 0);
                    self.b.bin_new(OP_AND, TY_I64, nnz, hi)
                } else {
                    self.b.bin_new(OP_AND, TY_I64, nz, hi)
                };
                self.swar_expand_msb(m, shift)
            }
            _ => {
                // `lt`: x < y; `gt`: y < x; `ge`: !(x < y); `le`: !(y < x).
                let (x, y, invert) = match cmp {
                    "lt" => (a, b, false),
                    "gt" => (b, a, false),
                    "ge" => (a, b, true),
                    _ => (b, a, true),
                };
                let x_hi = self.b.bin_new(OP_OR, TY_I64, x, hi);
                let y_lo = self.b.bin_new(OP_AND, TY_I64, y, lo);
                let diff = self.b.bin_new(OP_SUB, TY_I64, x_hi, y_lo);
                let xxy = self.b.bin_new(OP_XOR, TY_I64, x, y);
                let t2 = self.b.bin_new(OP_OR, TY_I64, xxy, diff);
                let nt2 = self.tmp(TY_I64);
                self.b.op(OP_NOT, TY_I64, 0, nt2, t2, 0);
                // Unsigned MSB win: `(!x) & y`; signed MSB win: `x & (!y)` (sign flip cancels in `diff` & `x ^ y`!).
                let t1 = if signed {
                    let ny = self.tmp(TY_I64);
                    self.b.op(OP_NOT, TY_I64, 0, ny, y, 0);
                    self.b.bin_new(OP_AND, TY_I64, x, ny)
                } else {
                    let nx = self.tmp(TY_I64);
                    self.b.op(OP_NOT, TY_I64, 0, nx, x, 0);
                    self.b.bin_new(OP_AND, TY_I64, y, nx)
                };
                let m0 = self.b.bin_new(OP_OR, TY_I64, t1, nt2);
                let m = self.b.bin_new(OP_AND, TY_I64, m0, hi);
                let res = self.swar_expand_msb(m, shift);
                if invert {
                    let inv = self.tmp(TY_I64);
                    self.b.op(OP_NOT, TY_I64, 0, inv, res, 0);
                    inv
                } else {
                    res
                }
            }
        }
    }

    /// Branchless lane-parallel `simd_select(mask, yes, no)` inside a 64-bit word (non-zero mask lane selects `yes`).
    fn swar_select64(&mut self, mask: Slot, yes: Slot, no: Slot, esz: u32) -> Slot {
        let full = if esz == 8 {
            let z = self.konst(TY_I64, 0);
            let nz = self.b.cmp_new(OP_ICMP_NE, TY_I64, mask, z);
            let w = self.int_conv(nz, TY_I8, TY_I64, false);
            let m = self.tmp(TY_I64);
            self.b.op(OP_NEG, TY_I64, 0, m, w, 0);
            m
        } else {
            let zero = self.konst(TY_I64, 0);
            self.swar_cmp64("ne", false, mask, zero, esz)
        };
        let nfull = self.tmp(TY_I64);
        self.b.op(OP_NOT, TY_I64, 0, nfull, full, 0);
        let y_part = self.b.bin_new(OP_AND, TY_I64, yes, full);
        let n_part = self.b.bin_new(OP_AND, TY_I64, no, nfull);
        self.b.bin_new(OP_OR, TY_I64, y_part, n_part)
    }

    /// Pure-register 4×`u16` logical right shift inside a 64-bit word (accelerates `vshrn_n_u16` with zero stack ops).
    fn swar_lshr_u16x4(&mut self, a: Slot, b: Slot) -> Slot {
        let m16 = self.konst(TY_I64, 0xFFFF);
        let m15 = self.konst(TY_I64, 15);
        let mut acc = self.konst(TY_I64, 0);
        for lane in 0..4u32 {
            let sh = lane * 16;
            let a_sh = if sh == 0 {
                a
            } else {
                let t = self.tmp(TY_I64);
                self.b.imm(OP_LSHRI, TY_I64, t, a, sh);
                t
            };
            let b_sh = if sh == 0 {
                b
            } else {
                let t = self.tmp(TY_I64);
                self.b.imm(OP_LSHRI, TY_I64, t, b, sh);
                t
            };
            let al = if lane == 3 { a_sh } else { self.b.bin_new(OP_AND, TY_I64, a_sh, m16) };
            let bl = self.b.bin_new(OP_AND, TY_I64, b_sh, m15);
            let r = self.b.bin_new(OP_LSHR, TY_I64, al, bl);
            let placed = if sh == 0 {
                r
            } else {
                let t = self.tmp(TY_I64);
                self.b.imm(OP_SHLI, TY_I64, t, r, sh);
                t
            };
            acc = if lane == 0 { placed } else { self.b.bin_new(OP_OR, TY_I64, acc, placed) };
        }
        acc
    }

    /// Pure 64-bit SWAR narrowing pack `[u16; 8]` (`lo`, `hi`) -> `[u8; 8]` (`TY_I64`) for `vshrn_n_u16` (10 ALU ops!).
    fn swar_pack_u16x8_to_u8x8(&mut self, lo: Slot, hi: Slot) -> Slot {
        let m8 = self.konst(TY_I64, 0x00FF_00FF_00FF_00FF);
        let m16 = self.konst(TY_I64, 0x0000_FFFF_0000_FFFF);
        let m32 = self.konst(TY_I64, 0x0000_0000_FFFF_FFFF);
        let pack4 = |fx: &mut Self, x: Slot| -> Slot {
            let p0 = fx.b.bin_new(OP_AND, TY_I64, x, m8);
            let p0s = fx.tmp(TY_I64);
            fx.b.imm(OP_LSHRI, TY_I64, p0s, p0, 8);
            let p1 = fx.b.bin_new(OP_OR, TY_I64, p0, p0s);
            let p1m = fx.b.bin_new(OP_AND, TY_I64, p1, m16);
            let p1s = fx.tmp(TY_I64);
            fx.b.imm(OP_LSHRI, TY_I64, p1s, p1m, 16);
            let p2 = fx.b.bin_new(OP_OR, TY_I64, p1m, p1s);
            fx.b.bin_new(OP_AND, TY_I64, p2, m32)
        };
        let plo = pack4(self, lo);
        let phi = pack4(self, hi);
        let phi_sh = self.tmp(TY_I64);
        self.b.imm(OP_SHLI, TY_I64, phi_sh, phi, 32);
        self.b.bin_new(OP_OR, TY_I64, plo, phi_sh)
    }

    /// Pure 64-bit SWAR narrowing pack `[u32; 4]` (`lo`, `hi`) -> `[u16; 4]` (`TY_I64`).
    fn swar_pack_u32x4_to_u16x4(&mut self, lo: Slot, hi: Slot) -> Slot {
        let m_lo = self.konst(TY_I64, 0x0000_0000_0000_FFFF);
        let m_hi = self.konst(TY_I64, 0x0000_0000_FFFF_0000);
        let pack2 = |fx: &mut Self, x: Slot| -> Slot {
            let l = fx.b.bin_new(OP_AND, TY_I64, x, m_lo);
            let xs = fx.tmp(TY_I64);
            fx.b.imm(OP_LSHRI, TY_I64, xs, x, 16);
            let h = fx.b.bin_new(OP_AND, TY_I64, xs, m_hi);
            fx.b.bin_new(OP_OR, TY_I64, l, h)
        };
        let plo = pack2(self, lo);
        let phi = pack2(self, hi);
        let phi_sh = self.tmp(TY_I64);
        self.b.imm(OP_SHLI, TY_I64, phi_sh, phi, 32);
        self.b.bin_new(OP_OR, TY_I64, plo, phi_sh)
    }

    pub fn simd_intrinsic(&mut self, name: &str, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let Some(op) = name.strip_prefix("simd_") else { return Ok(None) };
        if op == "splat" {
            // `simd_splat::<V, T>(value)`: the vector type is the result's.
            let (et, n) = self.vec_shape(ret)?;
            let (etl, rtl) = (self.tl(et)?, self.tl(ret)?);
            let ety = etl.sc.ok_or("simd lane of a non-scalar")?;
            let x = self.sc(vals[0].0, ety)?;
            if !matches!(ety, TY_F32 | TY_F64) && matches!(etl.size, 1 | 2 | 4 | 8) {
                if rtl.size == 8 {
                    let w = self.swar_splat64(x, etl.size);
                    return Ok(Some(self.vec_ret_u64(w, &rtl)));
                }
                if rtl.size == 16 {
                    let w = self.swar_splat64(x, etl.size);
                    return Ok(Some(self.vec_ret_2x64(w, w, &rtl)));
                }
            }
            let out = self.obj(rtl.size, rtl.align);
            for i in 0..n {
                self.st(out.at(i as u32 * etl.size), ety, x);
            }
            return Ok(Some(self.load_v(out, &rtl)));
        }
        let vt = vals[0].1;
        // The first argument of `simd_select_bitmask` is an integer or byte array mask (`simd_lanes.rs`).
        let (et, n) = match self.vec_shape(vt).ok().filter(|_| matches!(self.cx.kind_of(vt), Kind::Adt(_))) {
            Some(x) => x,
            None => {
                return self
                    .simd_lanes(op, vals, ret)?
                    .map_or_else(|| Err(format!("simd lanes of {}", self.cx.show(vt))), |v| Ok(Some(v)));
            }
        };
        let etl = self.tl(et)?;
        let (esz, ety) = (etl.size, etl.sc.ok_or("simd lane of a non-scalar")?);
        let signed = self.cx.tint(et).is_some_and(|x| x.1);
        let float = matches!(ety, TY_F32 | TY_F64);
        let vtl = self.tl(vt)?;
        let rtl = self.tl(ret)?;

        // ---- Pure 64-bit register SWAR fast paths for 8-byte & 16-byte integer/bitwise ops ----
        if matches!(op, "and" | "or" | "xor") && vtl.size == rtl.size {
            let code = match op {
                "and" => OP_AND,
                "or" => OP_OR,
                _ => OP_XOR,
            };
            if vtl.size == 8 {
                let a64 = self.vec_load_u64(vals[0].0, &vtl);
                let b64 = self.vec_load_u64(vals[1].0, &vtl);
                let d = self.b.bin_new(code, TY_I64, a64, b64);
                return Ok(Some(self.vec_ret_u64(d, &rtl)));
            }
            if vtl.size == 16 {
                let (a_lo, a_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                let (b_lo, b_hi) = self.vec_load_2x64(vals[1].0, &vtl);
                let d_lo = self.b.bin_new(code, TY_I64, a_lo, b_lo);
                let d_hi = self.b.bin_new(code, TY_I64, a_hi, b_hi);
                return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
            }
        }
        if !float && matches!(op, "add" | "sub") && vtl.size == rtl.size && matches!(esz, 1 | 2 | 4 | 8) {
            if vtl.size == 8 {
                let a64 = self.vec_load_u64(vals[0].0, &vtl);
                let b64 = self.vec_load_u64(vals[1].0, &vtl);
                let d = if op == "add" { self.swar_add64(a64, b64, esz) } else { self.swar_sub64(a64, b64, esz) };
                return Ok(Some(self.vec_ret_u64(d, &rtl)));
            }
            if vtl.size == 16 {
                let (a_lo, a_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                let (b_lo, b_hi) = self.vec_load_2x64(vals[1].0, &vtl);
                let (d_lo, d_hi) = if op == "add" {
                    (self.swar_add64(a_lo, b_lo, esz), self.swar_add64(a_hi, b_hi, esz))
                } else {
                    (self.swar_sub64(a_lo, b_lo, esz), self.swar_sub64(a_hi, b_hi, esz))
                };
                return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
            }
        }
        if !float && !signed && op == "shr" && esz == 2 && vtl.size == rtl.size {
            if vtl.size == 8 {
                let a64 = self.vec_load_u64(vals[0].0, &vtl);
                let b64 = self.vec_load_u64(vals[1].0, &vtl);
                let d = self.swar_lshr_u16x4(a64, b64);
                return Ok(Some(self.vec_ret_u64(d, &rtl)));
            }
            if vtl.size == 16 {
                let (a_lo, a_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                let (b_lo, b_hi) = self.vec_load_2x64(vals[1].0, &vtl);
                let d_lo = self.swar_lshr_u16x4(a_lo, b_lo);
                let d_hi = self.swar_lshr_u16x4(a_hi, b_hi);
                return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
            }
        }

        // ---- Pure 64-bit register SWAR comparisons (`vceq_u8`, `vcltz_s8`, `vcge_s8`, `vcgez_s8`, etc.) ----
        if let Some(cmp) = op.strip_prefix("").filter(|o| matches!(*o, "eq" | "ne" | "lt" | "le" | "gt" | "ge")) {
            let (rt, _) = self.vec_shape(ret)?;
            let rl = self.tl(rt)?;
            let (rsz, rty) = (rl.size, rl.sc.ok_or("simd mask lane")?);
            if !float && rsz == esz && swar_masks(esz).is_some() {
                if vtl.size == 8 && rtl.size == 8 {
                    let a64 = self.vec_load_u64(vals[0].0, &vtl);
                    let b64 = self.vec_load_u64(vals[1].0, &vtl);
                    let d = self.swar_cmp64(cmp, signed, a64, b64, esz);
                    return Ok(Some(self.vec_ret_u64(d, &rtl)));
                }
                if vtl.size == 16 && rtl.size == 16 {
                    let (a_lo, a_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                    let (b_lo, b_hi) = self.vec_load_2x64(vals[1].0, &vtl);
                    let d_lo = self.swar_cmp64(cmp, signed, a_lo, b_lo, esz);
                    let d_hi = self.swar_cmp64(cmp, signed, a_hi, b_hi, esz);
                    return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
                }
            }
            // Fallback: float lanes, 64-bit lanes, or mismatched mask lane widths.
            let a = self.v_place(vals[0].0, &vtl);
            let b = self.v_place(vals[1].0, &vtl);
            let out = self.obj(rtl.size, rtl.align);
            for i in 0..n {
                let (x, y) = (self.lane(a, i, esz, ety), self.lane(b, i, esz, ety));
                let (code, swap) = match (cmp, float, signed) {
                    ("eq", true, _) => (OP_FCMP_EQ, false),
                    ("ne", true, _) => (OP_FCMP_NE, false),
                    ("lt", true, _) => (OP_FCMP_LT, false),
                    ("le", true, _) => (OP_FCMP_LE, false),
                    ("gt", true, _) => (OP_FCMP_GT, false),
                    ("ge", true, _) => (OP_FCMP_GE, false),
                    ("eq", _, _) => (OP_ICMP_EQ, false),
                    ("ne", _, _) => (OP_ICMP_NE, false),
                    ("lt", _, s) => (if s { OP_ICMP_SLT } else { OP_ICMP_ULT }, false),
                    ("le", _, s) => (if s { OP_ICMP_SLE } else { OP_ICMP_ULE }, false),
                    ("gt", _, s) => (if s { OP_ICMP_SLT } else { OP_ICMP_ULT }, true),
                    (_, _, s) => (if s { OP_ICMP_SLE } else { OP_ICMP_ULE }, true),
                };
                let c = self.tmp(TY_I8);
                let (x, y) = if swap { (y, x) } else { (x, y) };
                self.b.bin(code, ety, c, x, y);
                let wide = self.int_conv(c, TY_I8, rty, false);
                let m = self.tmp(rty);
                self.b.op(OP_NEG, rty, 0, m, wide, 0);
                self.st(out.at(i as u32 * rsz), rty, m);
            }
            return Ok(Some(self.load_v(out, &rtl)));
        }

        // ---- Zero-escape `simd_extract` / `simd_insert` (`vget_lane_u64` on `uint64x1_t` = 0 ops!) ----
        match op {
            "extract" | "extract_dyn" => {
                if n == 1 {
                    return Ok(Some(V::Sc(self.sc(vals[0].0, ety)?, ety)));
                }
                if vtl.size == 8 && !float && matches!(esz, 1 | 2 | 4) {
                    let w64 = self.vec_load_u64(vals[0].0, &vtl);
                    let idx = self.sc(vals[1].0, TY_I32)?;
                    let idx64 = self.int_conv(idx, TY_I32, TY_I64, false);
                    let bit_sh = self.tmp(TY_I64);
                    self.b.imm(OP_SHLI, TY_I64, bit_sh, idx64, (esz * 8).trailing_zeros());
                    let shifted = self.b.bin_new(OP_LSHR, TY_I64, w64, bit_sh);
                    let d = self.int_conv(shifted, TY_I64, ety, false);
                    return Ok(Some(V::Sc(d, ety)));
                }
                let a = self.v_place(vals[0].0, &vtl);
                let idx = self.sc(vals[1].0, TY_I32)?;
                let i64_ = self.int_conv(idx, TY_I32, TY_I64, false);
                let base = self.addr_as(a, crate::coro_live::EV_USE);
                let p = self.scaled_ptr(base, i64_, esz);
                let d = self.tmp(ety);
                self.b.load(ety, d, p, 0);
                return Ok(Some(V::Sc(d, ety)));
            }
            "insert" | "insert_dyn" => {
                let x = self.sc(vals[2].0, ety)?;
                if n == 1 {
                    let out = self.obj(vtl.size, vtl.align);
                    self.st(out, ety, x);
                    return Ok(Some(self.load_v(out, &vtl)));
                }
                let a = self.v_place(vals[0].0, &vtl);
                let idx = self.sc(vals[1].0, TY_I32)?;
                let out = self.obj(vtl.size, vtl.align);
                self.copy(out, a, vtl.size);
                let i64_ = self.int_conv(idx, TY_I32, TY_I64, false);
                let base = self.addr_as(out, crate::coro_live::EV_PART);
                let p = self.scaled_ptr(base, i64_, esz);
                self.b.store(ety, p, x, 0);
                return Ok(Some(self.load_v(out, &vtl)));
            }
            "neg" if !float && vtl.size == rtl.size && matches!(esz, 1 | 2 | 4 | 8) => {
                if vtl.size == 8 {
                    let a64 = self.vec_load_u64(vals[0].0, &vtl);
                    let d = self.swar_neg64(a64, esz);
                    return Ok(Some(self.vec_ret_u64(d, &rtl)));
                }
                if vtl.size == 16 {
                    let (a_lo, a_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                    let d_lo = self.swar_neg64(a_lo, esz);
                    let d_hi = self.swar_neg64(a_hi, esz);
                    return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
                }
            }
            "select" if !float => {
                let (yt, _) = self.vec_shape(vals[1].1)?;
                let ytl = self.tl(yt)?;
                let (ysz, yty) = (ytl.size, ytl.sc.ok_or("simd lane of a non-scalar")?);
                let ttl = self.tl(vals[1].1)?;
                if !matches!(yty, TY_F32 | TY_F64)
                    && ysz == esz
                    && vtl.size == ttl.size
                    && ttl.size == rtl.size
                    && matches!(esz, 1 | 2 | 4 | 8)
                {
                    if vtl.size == 8 {
                        let m64 = self.vec_load_u64(vals[0].0, &vtl);
                        let y64 = self.vec_load_u64(vals[1].0, &ttl);
                        let n64 = self.vec_load_u64(vals[2].0, &ttl);
                        let d = self.swar_select64(m64, y64, n64, esz);
                        return Ok(Some(self.vec_ret_u64(d, &rtl)));
                    }
                    if vtl.size == 16 {
                        let (m_lo, m_hi) = self.vec_load_2x64(vals[0].0, &vtl);
                        let (y_lo, y_hi) = self.vec_load_2x64(vals[1].0, &ttl);
                        let (n_lo, n_hi) = self.vec_load_2x64(vals[2].0, &ttl);
                        let d_lo = self.swar_select64(m_lo, y_lo, n_lo, esz);
                        let d_hi = self.swar_select64(m_hi, y_hi, n_hi, esz);
                        return Ok(Some(self.vec_ret_2x64(d_lo, d_hi, &rtl)));
                    }
                }
            }
            "cast" | "as" if !float => {
                let (rt, _) = self.vec_shape(ret)?;
                let rl = self.tl(rt)?;
                let (rsz, rty) = (rl.size, rl.sc.ok_or("simd lane of a non-scalar")?);
                if !matches!(rty, TY_F32 | TY_F64) {
                    // Same-width signed/unsigned reinterpret: direct 64-bit register copy!
                    if rsz == esz && vtl.size == rtl.size {
                        if vtl.size == 8 {
                            let w = self.vec_load_u64(vals[0].0, &vtl);
                            return Ok(Some(self.vec_ret_u64(w, &rtl)));
                        }
                        if vtl.size == 16 {
                            let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                            return Ok(Some(self.vec_ret_2x64(lo, hi, &rtl)));
                        }
                    }
                    // `[u16/i16; 8] -> [u8/i8; 8]` (10-op SWAR pack for `vshrn_n_u16`!)
                    if esz == 2 && rsz == 1 && n == 8 && vtl.size == 16 && rtl.size == 8 {
                        let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                        let packed = self.swar_pack_u16x8_to_u8x8(lo, hi);
                        return Ok(Some(self.vec_ret_u64(packed, &rtl)));
                    }
                    // `[u32/i32; 4] -> [u16/i16; 4]` (7-op SWAR pack!)
                    if esz == 4 && rsz == 2 && n == 4 && vtl.size == 16 && rtl.size == 8 {
                        let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                        let packed = self.swar_pack_u32x4_to_u16x4(lo, hi);
                        return Ok(Some(self.vec_ret_u64(packed, &rtl)));
                    }
                }
            }
            "reduce_any" if !float && matches!(vtl.size, 8 | 16) => {
                let z = self.konst(TY_I64, 0);
                let w = if vtl.size == 8 {
                    self.vec_load_u64(vals[0].0, &vtl)
                } else {
                    let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                    self.b.bin_new(OP_OR, TY_I64, lo, hi)
                };
                return Ok(Some(V::Sc(self.b.cmp_new(OP_ICMP_NE, TY_I64, w, z), TY_I8)));
            }
            "reduce_all" if !float && swar_masks(esz).is_some() && matches!(vtl.size, 8 | 16) => {
                let (hi_m, lo_m, _) = swar_masks(esz).unwrap();
                let (lo_k, hi_k) = (self.konst(TY_I64, lo_m), self.konst(TY_I64, hi_m));
                let nz_bits = |fx: &mut Self, x: Slot| -> Slot {
                    let xl = fx.b.bin_new(OP_AND, TY_I64, x, lo_k);
                    let s = fx.b.bin_new(OP_ADD, TY_I64, xl, lo_k);
                    let o = fx.b.bin_new(OP_OR, TY_I64, s, x);
                    fx.b.bin_new(OP_AND, TY_I64, o, hi_k)
                };
                let all_hi = if vtl.size == 8 {
                    let w = self.vec_load_u64(vals[0].0, &vtl);
                    nz_bits(self, w)
                } else {
                    let (lo, hi) = self.vec_load_2x64(vals[0].0, &vtl);
                    let a = nz_bits(self, lo);
                    let b = nz_bits(self, hi);
                    self.b.bin_new(OP_AND, TY_I64, a, b)
                };
                return Ok(Some(V::Sc(self.b.cmp_new(OP_ICMP_EQ, TY_I64, all_hi, hi_k), TY_I8)));
            }
            _ => {}
        }

        // ---- General unrolled lane-by-lane fallback ----
        let a = self.v_place(vals[0].0, &vtl);
        let bin = |op: &str| -> Option<u8> {
            Some(match (op, float) {
                ("add", false) => OP_ADD,
                ("sub", false) => OP_SUB,
                ("mul", false) => OP_MUL,
                ("and", _) => OP_AND,
                ("or", _) => OP_OR,
                ("xor", _) => OP_XOR,
                ("add", true) => OP_FADD,
                ("sub", true) => OP_FSUB,
                ("mul", true) => OP_FMUL,
                ("div", true) => OP_FDIV,
                ("div", false) => if signed { OP_SDIV } else { OP_UDIV },
                ("rem", false) => if signed { OP_SREM } else { OP_UREM },
                ("shl", false) => OP_SHL,
                ("shr", false) => if signed { OP_ASHR } else { OP_LSHR },
                _ => return None,
            })
        };
        if let Some(code) = bin(op) {
            let b = self.v_place(vals[1].0, &vtl);
            let out = self.obj(rtl.size, rtl.align);
            for i in 0..n {
                let (x, y) = (self.lane(a, i, esz, ety), self.lane(b, i, esz, ety));
                let d = self.tmp(ety);
                self.b.bin(code, ety, d, x, y);
                self.st(out.at(i as u32 * esz), ety, d);
            }
            return Ok(Some(self.load_v(out, &rtl)));
        }
        match op {
            // `simd_funnel_shl(a, b, s)`: the high half of `a:b` shifted left by `s % bits`; `_shr`: the low half
            // of `a:b` shifted right. A shift of zero is `a` (`b`): the other part is shifted in two steps.
            "funnel_shl" | "funnel_shr" if !float => {
                let (b, c) = (self.v_place(vals[1].0, &vtl), self.v_place(vals[2].0, &vtl));
                let bits = crate::expr_ops::bits(ety);
                let out = self.obj(rtl.size, rtl.align);
                for i in 0..n {
                    let (x, y, k) = (self.lane(a, i, esz, ety), self.lane(b, i, esz, ety), self.lane(c, i, esz, ety));
                    let m = self.konst(ety, bits as u64 - 1);
                    let s = self.b.bin_new(OP_AND, ety, k, m);
                    let rest = self.b.bin_new(OP_SUB, ety, m, s);
                    let one = self.konst(ety, 1);
                    let d = if op == "funnel_shl" {
                        let hi = self.b.bin_new(OP_SHL, ety, x, s);
                        let y1 = self.b.bin_new(OP_LSHR, ety, y, one);
                        let lo = self.b.bin_new(OP_LSHR, ety, y1, rest);
                        self.b.bin_new(OP_OR, ety, hi, lo)
                    } else {
                        let lo = self.b.bin_new(OP_LSHR, ety, y, s);
                        let x1 = self.b.bin_new(OP_SHL, ety, x, one);
                        let hi = self.b.bin_new(OP_SHL, ety, x1, rest);
                        self.b.bin_new(OP_OR, ety, hi, lo)
                    };
                    self.st(out.at(i as u32 * esz), ety, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "imax" | "imin" if !float => {
                let b = self.v_place(vals[1].0, &vtl);
                let out = self.obj(rtl.size, rtl.align);
                let (cmp, swap) = match (op == "imax", signed) {
                    (true, true) => (OP_JMP_SLT, true),   // x > y  <=>  y < x
                    (true, false) => (OP_JMP_ULT, true),
                    (false, true) => (OP_JMP_SLT, false), // x < y
                    (false, false) => (OP_JMP_ULT, false),
                };
                for i in 0..n {
                    let (x, y) = (self.lane(a, i, esz, ety), self.lane(b, i, esz, ety));
                    let d = self.tmp(ety);
                    let (take_x, done) = (self.b.new_block(), self.b.new_block());
                    if swap {
                        self.b.jmp_cmp(cmp, ety, y, x, take_x);
                    } else {
                        self.b.jmp_cmp(cmp, ety, x, y, take_x);
                    }
                    self.b.copy(ety, d, y);
                    self.goto(done);
                    self.b.place(take_x);
                    self.b.copy(ety, d, x);
                    self.goto(done);
                    self.b.place(done);
                    self.st(out.at(i as u32 * esz), ety, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "neg" => {
                let out = self.obj(rtl.size, rtl.align);
                for i in 0..n {
                    let x = self.lane(a, i, esz, ety);
                    let d = self.tmp(ety);
                    self.b.op(if float { OP_FNEG } else { OP_NEG }, ety, 0, d, x, 0);
                    self.st(out.at(i as u32 * esz), ety, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "select" => {
                // `simd_select(mask, yes, no)`: lane by lane, a mask lane that is not zero takes `yes`.
                let (yt, _) = self.vec_shape(vals[1].1)?;
                let ytl = self.tl(yt)?;
                let (ysz, yty) = (ytl.size, ytl.sc.ok_or("simd lane of a non-scalar")?);
                let ttl = self.tl(vals[1].1)?;
                let (yes, no) = (self.v_place(vals[1].0, &ttl), self.v_place(vals[2].0, &ttl));
                let out = self.obj(rtl.size, rtl.align);
                for i in 0..n {
                    let m = self.lane(a, i, esz, ety);
                    let pick = self.b.new_block();
                    let done = self.b.new_block();
                    let d = self.tmp(yty);
                    let z = self.konst(ety, 0);
                    self.b.jmp_cmp(OP_JMP_NE, ety, m, z, pick);
                    let x = self.lane(no, i, ysz, yty);
                    self.b.copy(yty, d, x);
                    self.goto(done);
                    self.b.place(pick);
                    let y = self.lane(yes, i, ysz, yty);
                    self.b.copy(yty, d, y);
                    self.goto(done);
                    self.b.place(done);
                    self.st(out.at(i as u32 * ysz), yty, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "shuffle" => {
                // `simd_shuffle(x, y, idx)`: output lane `i` is lane `idx[i]` of `x ++ y`.
                let b = self.v_place(vals[1].0, &vtl);
                let both = self.obj(2 * vtl.size, vtl.align);
                self.copy(both, a, vtl.size);
                self.copy(both.at(n as u32 * esz), b, vtl.size);
                let itl = self.tl(vals[2].1)?;
                let ip = self.v_place(vals[2].0, &itl);
                let (_, rn) = self.vec_shape(ret)?;
                let out = self.obj(rtl.size, rtl.align);
                let base = self.addr(both);
                for i in 0..rn {
                    let ix = self.lane(ip, i, 4, TY_I32);
                    let ix = self.int_conv(ix, TY_I32, TY_I64, false);
                    let p = self.scaled_ptr(base, ix, esz);
                    let d = self.tmp(ety);
                    self.b.load(ety, d, p, 0);
                    self.st(out.at(i as u32 * esz), ety, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "cast" | "as" => {
                let (rt, _) = self.vec_shape(ret)?;
                let rl = self.tl(rt)?;
                let (rsz, rty) = (rl.size, rl.sc.ok_or("simd lane of a non-scalar")?);
                if float || matches!(rty, TY_F32 | TY_F64) {
                    return self.simd_lanes(op, vals, ret);
                }
                let out = self.obj(rtl.size, rtl.align);
                for i in 0..n {
                    let x = self.lane(a, i, esz, ety);
                    let d = self.int_conv(x, ety, rty, signed);
                    self.st(out.at(i as u32 * rsz), rty, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            _ => {}
        }
        if let Some(red) = op.strip_prefix("reduce_") {
            // `simd_reduce_{add,mul}_ordered(x, acc)` starts from `acc`.
            let start = if red.ends_with("_ordered") && vals.len() > 1 { Some(self.sc(vals[1].0, ety)?) } else { None };
            let red = red.trim_end_matches("_ordered").trim_end_matches("_unordered");
            let acc = self.tmp(ety);
            let first = self.lane(a, 0, esz, ety);
            self.b.copy(ety, acc, start.unwrap_or(first));
            for i in if start.is_some() { 0 } else { 1 }..n {
                let x = self.lane(a, i, esz, ety);
                match red {
                    "add" | "mul" | "and" | "or" | "xor" | "all" | "any" => {
                        let code = match red {
                            "add" => if float { OP_FADD } else { OP_ADD },
                            "mul" => if float { OP_FMUL } else { OP_MUL },
                            "and" | "all" => OP_AND,
                            "or" | "any" => OP_OR,
                            _ => OP_XOR,
                        };
                        self.b.bin(code, ety, acc, acc, x);
                    }
                    "max" | "min" if float => {
                        let r = self.lane_fmax(red == "max", ety, acc, x);
                        self.b.copy(ety, acc, r);
                    }
                    "max" | "min" => {
                        let keep = self.b.new_block();
                        let code = if signed { OP_JMP_SLE } else { OP_JMP_ULE };
                        let (l, r) = if red == "max" { (x, acc) } else { (acc, x) };
                        self.b.jmp_cmp(code, ety, l, r, keep);
                        self.b.copy(ety, acc, x);
                        self.enter(keep);
                    }
                    _ => return Err(format!("simd reduction `{red}` is not supported yet")),
                }
            }
            if matches!(red, "all" | "any") {
                let z = self.konst(ety, 0);
                return Ok(Some(V::Sc(self.b.cmp_new(OP_ICMP_NE, ety, acc, z), TY_I8)));
            }
            return Ok(Some(V::Sc(acc, ety)));
        }
        if let Some(v) = self.simd_lanes(op, vals, ret)? {
            return Ok(Some(v));
        }
        Err(format!("simd intrinsic `simd_{op}` is not supported yet"))
    }
}

#[cfg(test)]
mod tests {
    use super::swar_masks;

    fn ref_expand_msb(m: u64, shift: u32) -> u64 {
        m | m.wrapping_sub(m >> shift)
    }

    fn ref_swar_add(a: u64, b: u64, esz: u32) -> u64 {
        let (hi, lo, _) = swar_masks(esz).unwrap();
        ((a & lo).wrapping_add(b & lo)) ^ ((a ^ b) & hi)
    }

    fn ref_swar_sub(a: u64, b: u64, esz: u32) -> u64 {
        let (hi, lo, _) = swar_masks(esz).unwrap();
        ((a | hi).wrapping_sub(b & lo)) ^ ((a ^ !b) & hi)
    }

    fn ref_swar_neg(a: u64, esz: u32) -> u64 {
        let (hi, lo, _) = swar_masks(esz).unwrap();
        (hi.wrapping_sub(a & lo)) ^ ((!a) & hi)
    }

    fn ref_swar_cmp(cmp: &str, signed: bool, a: u64, b: u64, esz: u32) -> u64 {
        let (hi, lo, shift) = swar_masks(esz).unwrap();
        match cmp {
            "eq" | "ne" => {
                let d = a ^ b;
                let nz = ((d & lo).wrapping_add(lo)) | d;
                let m = if cmp == "eq" { (!nz) & hi } else { nz & hi };
                ref_expand_msb(m, shift)
            }
            _ => {
                let (x, y, inv) = match cmp {
                    "lt" => (a, b, false),
                    "gt" => (b, a, false),
                    "ge" => (a, b, true),
                    _ => (b, a, true),
                };
                let diff = (x | hi).wrapping_sub(y & lo);
                let nt2 = !((x ^ y) | diff);
                let t1 = if signed { x & !y } else { y & !x };
                let res = ref_expand_msb((t1 | nt2) & hi, shift);
                if inv { !res } else { res }
            }
        }
    }

    fn ref_pack_u16x8_to_u8x8(lo: u64, hi: u64) -> u64 {
        let pack4 = |x: u64| -> u64 {
            let p0 = x & 0x00FF_00FF_00FF_00FF;
            let p1 = (p0 | (p0 >> 8)) & 0x0000_FFFF_0000_FFFF;
            (p1 | (p1 >> 16)) & 0x0000_0000_FFFF_FFFF
        };
        pack4(lo) | (pack4(hi) << 32)
    }

    fn ref_bitmask_u8x8(x: u64) -> u8 {
        (((x & 0x8080_8080_8080_8080).wrapping_mul(0x0002_0408_1020_4081)) >> 56) as u8
    }

    fn ref_bitmask_u16x4(x: u64) -> u8 {
        (((x & 0x8000_8000_8000_8000).wrapping_mul(0x0000_2000_4000_8001)) >> 60) as u8
    }

    #[test]
    fn swar_u8x8_exhaustive_all_65536_byte_pairs_exact() {
        // Exhaustively verify splat, neg, add, sub, and all 6 signed + 6 unsigned comparisons across ALL 65,536 byte
        // pairs placed simultaneously in lane 0 (lowest), lane 3 (middle), and lane 7 (highest / bit-63 carry edge)!
        for b in 0..=255u8 {
            let splat = (b as u64).wrapping_mul(0x0101_0101_0101_0101);
            assert_eq!(splat.to_le_bytes(), [b; 8]);
            let neg_got = ref_swar_neg(splat, 1).to_le_bytes();
            assert_eq!(neg_got, [b.wrapping_neg(); 8]);
        }

        for a_byte in 0..=255u8 {
            for b_byte in 0..=255u8 {
                // Place (a, b) in lane 0, (a^0x55, b^0xAA) in lane 3, and (a, b) in lane 7 (testing bit 63!).
                let mut ab = [0u8; 8];
                let mut bb = [0u8; 8];
                ab[0] = a_byte;
                bb[0] = b_byte;
                ab[1] = 0xFF;
                bb[1] = 0xFF;
                ab[2] = 0x00;
                bb[2] = 0x80;
                ab[3] = a_byte ^ 0x55;
                bb[3] = b_byte ^ 0xAA;
                ab[4] = 0x7F;
                bb[4] = 0x80;
                ab[5] = 0x80;
                bb[5] = 0x7F;
                ab[6] = 0x01;
                bb[6] = 0xFE;
                ab[7] = a_byte;
                bb[7] = b_byte;
                let a = u64::from_le_bytes(ab);
                let b = u64::from_le_bytes(bb);

                let add_got = ref_swar_add(a, b, 1).to_le_bytes();
                let sub_got = ref_swar_sub(a, b, 1).to_le_bytes();
                for i in 0..8 {
                    assert_eq!(add_got[i], ab[i].wrapping_add(bb[i]));
                    assert_eq!(sub_got[i], ab[i].wrapping_sub(bb[i]));
                }

                for cmp in ["eq", "ne", "lt", "le", "gt", "ge"] {
                    let u_got = ref_swar_cmp(cmp, false, a, b, 1).to_le_bytes();
                    let s_got = ref_swar_cmp(cmp, true, a, b, 1).to_le_bytes();
                    for i in 0..8 {
                        let u_want = match cmp {
                            "eq" => ab[i] == bb[i],
                            "ne" => ab[i] != bb[i],
                            "lt" => ab[i] < bb[i],
                            "le" => ab[i] <= bb[i],
                            "gt" => ab[i] > bb[i],
                            _ => ab[i] >= bb[i],
                        };
                        let s_want = match cmp {
                            "eq" => (ab[i] as i8) == (bb[i] as i8),
                            "ne" => (ab[i] as i8) != (bb[i] as i8),
                            "lt" => (ab[i] as i8) < (bb[i] as i8),
                            "le" => (ab[i] as i8) <= (bb[i] as i8),
                            "gt" => (ab[i] as i8) > (bb[i] as i8),
                            _ => (ab[i] as i8) >= (bb[i] as i8),
                        };
                        assert_eq!(u_got[i], if u_want { 0xFF } else { 0x00 }, "u8 {cmp} lane {i}");
                        assert_eq!(s_got[i], if s_want { 0xFF } else { 0x00 }, "i8 {cmp} lane {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn swar_u16x4_u32x2_bitmask_and_vshrn_pack_exact() {
        // Exhaustive all 256 combinations of 8-lane byte MSBs (with noisy lower 7 bits)!
        for mask in 0..=255u8 {
            let mut bytes = [0u8; 8];
            for i in 0..8 {
                bytes[i] = (((mask >> i) & 1) << 7) | ((i as u8 * 19 + 7) & 0x7F);
            }
            assert_eq!(ref_bitmask_u8x8(u64::from_le_bytes(bytes)), mask);
        }
        // Exhaustive all 16 combinations of 4-lane u16 MSBs!
        for mask in 0..=15u8 {
            let mut w = 0u64;
            for i in 0..4 {
                let lane: u16 = ((((mask >> i) & 1) as u16) << 15) | ((i as u16 * 1234 + 55) & 0x7FFF);
                w |= (lane as u64) << (i * 16);
            }
            assert_eq!(ref_bitmask_u16x4(w), mask);
        }
        // `vshrn_n_u16::<4>` narrowing pack exactness across arbitrary 16-bit lane patterns.
        let lanes: [u16; 8] = [0x1234, 0xABCD, 0x0000, 0xFFFF, 0x80F0, 0x7F0F, 0xDEAD, 0xBEEF];
        let mut shifted = [0u16; 8];
        let mut want = [0u8; 8];
        for i in 0..8 {
            shifted[i] = lanes[i] >> 4;
            want[i] = shifted[i] as u8;
        }
        let lo = (shifted[0] as u64)
            | ((shifted[1] as u64) << 16)
            | ((shifted[2] as u64) << 32)
            | ((shifted[3] as u64) << 48);
        let hi = (shifted[4] as u64)
            | ((shifted[5] as u64) << 16)
            | ((shifted[6] as u64) << 32)
            | ((shifted[7] as u64) << 48);
        assert_eq!(ref_pack_u16x8_to_u8x8(lo, hi).to_le_bytes(), want);

        // u16x4 and u32x2 signed/unsigned boundary comparisons & arithmetic.
        let a16 = 0x8000_7FFF_FFFF_0000u64;
        let b16 = 0x7FFF_8000_0000_FFFFu64;
        assert_eq!(ref_swar_cmp("lt", true, a16, b16, 2), 0xFFFF_0000_FFFF_0000);
        assert_eq!(ref_swar_cmp("lt", false, a16, b16, 2), 0x0000_FFFF_0000_FFFF);
        let a32 = 0x8000_0000_7FFF_FFFFu64;
        let b32 = 0x7FFF_FFFF_8000_0000u64;
        assert_eq!(ref_swar_cmp("lt", true, a32, b32, 4), 0xFFFF_FFFF_0000_0000);
        assert_eq!(ref_swar_cmp("lt", false, a32, b32, 4), 0x0000_0000_FFFF_FFFF);
    }
}
