//! More of `core::intrinsics::simd`, lane by lane through the scalar lowering of the same operation: bit counts and
//! byte swaps, saturating arithmetic, float rounding and square roots (the libm calls the scalar intrinsics use), `fma`,
//! `fabs`, `fmax`/`fmin`, casts with float lanes (Rust's `as`), and `simd_bitmask`.

use crate::R;
use crate::expr::V;
use crate::fx::{Fx, Pl};
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::tycx::Kind;

impl Fx<'_, '_, '_> {
    /// `(element type, lanes)` of a vector or array type.
    pub(crate) fn vec_shape(&mut self, t: u32) -> R<(u32, u64)> {
        match self.cx.kind_of(t) {
            Kind::Array(e, Some(n)) => return Ok((e, n)),
            Kind::Adt(_) => {}
            _ => return Err(format!("simd lanes of {}", self.cx.show(t))),
        }
        let f = self.field_tys(t, 0)?;
        match f.as_slice() {
            [a] => match self.cx.kind_of(*a) {
                Kind::Array(e, Some(n)) => Ok((e, n)),
                _ => Err(format!("simd vector {} without an array field", self.cx.show(t))),
            },
            fs if !fs.is_empty() => Ok((fs[0], fs.len() as u64)),
            _ => Err(format!("simd vector {} without lanes", self.cx.show(t))),
        }
    }

    /// The scalar of lane `i` of the vector `v` (of type `t`), as a value of the element type `et`.
    fn lane_v(&mut self, p: Pl, i: u64, et: u32) -> R<(V, u32)> {
        let etl = self.tl(et)?;
        let ty = etl.sc.ok_or("simd lane of a non-scalar")?;
        Ok((V::Sc(self.ld(p.at(i as u32 * etl.size), ty), ty), et))
    }

    /// A per-lane call of the libm function `c` (`floor`, `fmax`, ..; the `f` suffix added for `f32` lanes).
    /// The square root, which IEEE 754 defines to the last bit, is an instruction on every target.
    pub(crate) fn lane_libm(&mut self, c: &str, fty: u8, args: &[Slot]) -> Slot {
        if let ("sqrt", TY_F32 | TY_F64, &[x]) = (c, fty, args) {
            let d = self.tmp(fty);
            self.b.op(OP_FSQRT, fty, 0, d, x, 0);
            return d;
        }
        let imp = self.import_c(&format!("{c}{}", if fty == TY_F32 { "f" } else { "" }));
        for (i, &s) in args.iter().enumerate() {
            self.b.op(OP_ARGF, fty, i as u16, 0, s, 0);
        }
        self.b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
        let d = self.tmp(fty);
        self.b.op(OP_RETVALF, fty, 0, d, 0, 0);
        d
    }

    /// `simd_<op>` for the operations of the module docs; `None` for others.
    pub fn simd_lanes(&mut self, op: &str, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let libm = match op {
            "floor" => Some("floor"),
            "ceil" => Some("ceil"),
            "trunc" => Some("trunc"),
            "round" => Some("round"),
            "round_ties_even" => Some("rint"),
            "fsqrt" => Some("sqrt"),
            "fma" | "relaxed_fma" => Some("fma"),
            // `maximumNumber`/`minimumNumber` (a NaN lane yields the other; the sign of zeros unspecified): `lane_fmax`,
            // libm's for `f16` lanes (through `f32`).
            "fmax" | "maximum_number_nsz" => Some("fmax"),
            "fmin" | "minimum_number_nsz" => Some("fmin"),
            "fsin" => Some("sin"),
            "fcos" => Some("cos"),
            "fexp" => Some("exp"),
            "fexp2" => Some("exp2"),
            "flog" => Some("log"),
            "flog2" => Some("log2"),
            "flog10" => Some("log10"),
            // Float `%` (`simd_rem` on float lanes; integer lanes are `simd.rs`'s).
            "rem" => Some("fmod"),
            _ => None,
        };
        if let Some(v) = self.simd_memory(op, vals, ret)? {
            return Ok(Some(v));
        }
        let known = libm.is_some()
            || matches!(
                op,
                "bswap"
                    | "bitreverse"
                    | "ctlz"
                    | "cttz"
                    | "ctpop"
                    | "saturating_add"
                    | "saturating_sub"
                    | "fabs"
                    | "cast"
                    | "as"
                    | "bitmask"
            );
        if !known {
            return Ok(None);
        }
        let vt = vals[0].1;
        let (et, n) = self.vec_shape(vt)?;
        let ins: Vec<Pl> = vals.iter().map(|&(v, t)| { let tl = self.tl(t)?; Ok(self.v_place(v, &tl)) }).collect::<R<_>>()?;
        if op == "bitmask" {
            return self.simd_bitmask(ins[0], et, n, ret).map(Some);
        }
        let (rt, rn) = self.vec_shape(ret)?;
        if rn != n {
            return Err(format!("simd_{op} from {n} lanes to {rn}"));
        }
        let (rtl, retl) = (self.tl(ret)?, self.tl(rt)?);
        let rty = retl.sc.ok_or("simd lane of a non-scalar")?;
        let out = self.obj(rtl.size, rtl.align);
        for i in 0..n {
            let lanes: Vec<(V, u32)> = ins.iter().map(|&p| self.lane_v(p, i, et)).collect::<R<_>>()?;
            let r = match op {
                "cast" | "as" => self.scalar_cast(lanes[0].0, et, rt)?,
                "fabs" => {
                    let fty = self.tl(et)?.sc.ok_or("fabs lane")?;
                    let ity = match fty {
                        TY_F32 => TY_I32,
                        TY_F64 => TY_I64,
                        t => t,
                    };
                    let bits = self.ld(ins[0].at(i as u32 * crate::place::tsize(ity)), ity);
                    let m = self.konst(ity, (1u64 << (crate::expr_ops::bits(ity) - 1)) - 1);
                    let d = self.b.bin_new(OP_AND, ity, bits, m);
                    self.st(out.at(i as u32 * crate::place::tsize(ity)), ity, d);
                    continue;
                }
                "fmax" | "fmin" | "maximum_number_nsz" | "minimum_number_nsz" if !self.is_f16(et) => {
                    let fty = self.tl(et)?.sc.ok_or("float lane")?;
                    let (a, b) = (self.sc(lanes[0].0, fty)?, self.sc(lanes[1].0, fty)?);
                    V::Sc(self.lane_fmax(matches!(op, "fmax" | "maximum_number_nsz"), fty, a, b), fty)
                }
                _ if libm.is_some() && self.is_f16(et) => {
                    // Exact through `f32` for the roundings and `sqrt` (`half.rs`); `fma` through `f64`.
                    let wide = if libm == Some("fma") { TY_F64 } else { TY_F32 };
                    let mut args = vec![];
                    for &(v, _) in &lanes {
                        let h = self.sc(v, TY_I16)?;
                        args.push(self.half_to(h, wide));
                    }
                    let r = self.lane_libm(libm.unwrap(), wide, &args);
                    V::Sc(self.half_from(r, wide), TY_I16)
                }
                _ if libm.is_some() => {
                    let fty = self.tl(et)?.sc.ok_or("float lane")?;
                    let args: Vec<Slot> = lanes.iter().map(|&(v, _)| self.sc(v, fty)).collect::<R<_>>()?;
                    V::Sc(self.lane_libm(libm.unwrap(), fty, &args), fty)
                }
                _ => self.intrinsic_bits(op, &lanes, rt)?.ok_or_else(|| format!("simd_{op}"))?,
            };
            let s = self.sc(r, rty)?;
            self.st(out.at(i as u32 * retl.size), rty, s);
        }
        Ok(Some(self.load_v(out, &rtl)))
    }

    /// `simd_bitmask`: bit `i` of the result is the top bit of mask lane `i` (an integer result, or the bytes of one
    /// as an array). Uses pure 64-bit SWAR multiply-shift for 8-byte and 16-byte integer mask vectors.
    fn simd_bitmask(&mut self, m: Pl, et: u32, n: u64, ret: u32) -> R<V> {
        let etl = self.tl(et)?;
        let ety = etl.sc.ok_or("bitmask lane")?;
        let rtl = self.tl(ret)?;
        if n > 64 {
            return Err(format!("simd_bitmask of {n} lanes"));
        }

        // Pure 64-bit SWAR fast paths for 8-byte & 16-byte integer mask vectors (zero per-lane stack loops!):
        // - `[u8/i8; 8]`:  `((x & 0x8080_8080_8080_8080) * 0x0002_0408_1020_4081) >> 56`
        // - `[u16/i16; 4]`: `((x & 0x8000_8000_8000_8000) * 0x0000_2000_4000_8001) >> 60`
        // - `[u32/i32; 2]`: `((x >> 31) & 1) | ((x >> 62) & 2)`
        let bitmask_u8x8 = |fx: &mut Self, w: Slot| -> Slot {
            let hi = fx.konst(TY_I64, 0x8080_8080_8080_8080);
            let magic = fx.konst(TY_I64, 0x0002_0408_1020_4081);
            let msbs = fx.b.bin_new(OP_AND, TY_I64, w, hi);
            let prod = fx.b.bin_new(OP_MUL, TY_I64, msbs, magic);
            let out = fx.tmp(TY_I64);
            fx.b.imm(OP_LSHRI, TY_I64, out, prod, 56);
            out
        };
        let bitmask_u16x4 = |fx: &mut Self, w: Slot| -> Slot {
            let hi = fx.konst(TY_I64, 0x8000_8000_8000_8000);
            let magic = fx.konst(TY_I64, 0x0000_2000_4000_8001);
            let msbs = fx.b.bin_new(OP_AND, TY_I64, w, hi);
            let prod = fx.b.bin_new(OP_MUL, TY_I64, msbs, magic);
            let out = fx.tmp(TY_I64);
            fx.b.imm(OP_LSHRI, TY_I64, out, prod, 60);
            out
        };
        let bitmask_u32x2 = |fx: &mut Self, w: Slot| -> Slot {
            let one = fx.konst(TY_I64, 1);
            let two = fx.konst(TY_I64, 2);
            let b0s = fx.tmp(TY_I64);
            fx.b.imm(OP_LSHRI, TY_I64, b0s, w, 31);
            let b0 = fx.b.bin_new(OP_AND, TY_I64, b0s, one);
            let b1s = fx.tmp(TY_I64);
            fx.b.imm(OP_LSHRI, TY_I64, b1s, w, 62);
            let b1 = fx.b.bin_new(OP_AND, TY_I64, b1s, two);
            fx.b.bin_new(OP_OR, TY_I64, b0, b1)
        };

        let acc = match (etl.size, n) {
            (1, 8) => {
                let w = self.ld(m, TY_I64);
                bitmask_u8x8(self, w)
            }
            (1, 16) => {
                let lo = self.ld(m, TY_I64);
                let hi = self.ld(m.at(8), TY_I64);
                let b_lo = bitmask_u8x8(self, lo);
                let b_hi = bitmask_u8x8(self, hi);
                let b_hi_sh = self.tmp(TY_I64);
                self.b.imm(OP_SHLI, TY_I64, b_hi_sh, b_hi, 8);
                self.b.bin_new(OP_OR, TY_I64, b_lo, b_hi_sh)
            }
            (2, 4) => {
                let w = self.ld(m, TY_I64);
                bitmask_u16x4(self, w)
            }
            (2, 8) => {
                let lo = self.ld(m, TY_I64);
                let hi = self.ld(m.at(8), TY_I64);
                let b_lo = bitmask_u16x4(self, lo);
                let b_hi = bitmask_u16x4(self, hi);
                let b_hi_sh = self.tmp(TY_I64);
                self.b.imm(OP_SHLI, TY_I64, b_hi_sh, b_hi, 4);
                self.b.bin_new(OP_OR, TY_I64, b_lo, b_hi_sh)
            }
            (4, 2) => {
                let w = self.ld(m, TY_I64);
                bitmask_u32x2(self, w)
            }
            (4, 4) => {
                let lo = self.ld(m, TY_I64);
                let hi = self.ld(m.at(8), TY_I64);
                let b_lo = bitmask_u32x2(self, lo);
                let b_hi = bitmask_u32x2(self, hi);
                let b_hi_sh = self.tmp(TY_I64);
                self.b.imm(OP_SHLI, TY_I64, b_hi_sh, b_hi, 2);
                self.b.bin_new(OP_OR, TY_I64, b_lo, b_hi_sh)
            }
            _ => {
                let acc = self.konst(TY_I64, 0);
                let top = crate::expr_ops::bits(ety) - 1;
                for i in 0..n {
                    let x = self.ld(m.at(i as u32 * etl.size), ety);
                    let b = self.tmp(ety);
                    self.b.imm(OP_LSHRI, ety, b, x, top);
                    let w = self.int_conv(b, ety, TY_I64, false);
                    let one = self.konst(TY_I64, 1);
                    let b1 = self.b.bin_new(OP_AND, TY_I64, w, one);
                    if i > 0 {
                        self.b.imm(OP_SHLI, TY_I64, b1, b1, i as u32);
                    }
                    self.b.bin(OP_OR, TY_I64, acc, acc, b1);
                }
                acc
            }
        };
        if let Some(rty) = rtl.sc {
            return Ok(V::Sc(self.int_conv(acc, TY_I64, rty, false), rty));
        }
        let out = self.obj(rtl.size.max(8), rtl.align);
        self.st(out, TY_I64, acc);
        Ok(self.load_v(out, &rtl))
    }
    /// `maximumNumber(a, b)` / `minimumNumber(a, b)` of two float lanes (IEEE 754-2019, matching AArch64 `fmaxnm`/`fminnm`).
    pub fn lane_fmax(&mut self, max: bool, fty: u8, a: Slot, b: Slot) -> Slot {
        let d = self.tmp(fty);
        self.b.copy(fty, d, a);
        let (take_b, done) = (self.b.new_block(), self.b.new_block());
        let nan_a = self.b.cmp_new(OP_FCMP_NE, fty, a, a);
        self.b.jmp_nz(nan_a, take_b);
        let nan_b = self.b.cmp_new(OP_FCMP_NE, fty, b, b);
        self.b.jmp_nz(nan_b, done);
        let better = self.b.cmp_new(if max { OP_FCMP_GT } else { OP_FCMP_LT }, fty, b, a);
        self.b.jmp_nz(better, take_b);
        let same = self.b.cmp_new(OP_FCMP_EQ, fty, a, b);
        self.b.jmp_z(same, done);
        // Equal (`+0.0` and `-0.0` among them): the bits of both meet.
        let (ity, w) = if fty == TY_F32 { (TY_I32, 4) } else { (TY_I64, 8) };
        let p = self.obj(2 * w, w);
        self.st(p, fty, a);
        self.st(p.at(w), fty, b);
        let (x, y) = (self.ld(p, ity), self.ld(p.at(w), ity));
        let z = self.b.bin_new(if max { OP_AND } else { OP_OR }, ity, x, y);
        self.st(p, ity, z);
        let r = self.ld(p, fty);
        self.b.copy(fty, d, r);
        self.goto(done);
        self.b.place(take_b);
        self.b.copy(fty, d, b);
        self.enter(done);
        d
    }

    /// Lane-wise memory, mask, and pointer intrinsics (`simd_select_bitmask`, `simd_gather`/`scatter`, `simd_masked_*`, `simd_*_ptr`/`arith_offset`).
    fn simd_memory(&mut self, op: &str, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        if !matches!(
            op,
            "select_bitmask" | "gather" | "scatter" | "masked_load" | "masked_store"
                | "cast_ptr" | "expose_provenance" | "with_exposed_provenance" | "arith_offset"
        ) {
            return Ok(None);
        }
        let ins: Vec<Pl> = vals.iter().map(|&(v, t)| { let tl = self.tl(t)?; Ok(self.v_place(v, &tl)) }).collect::<R<_>>()?;
        let data = match op {
            "select_bitmask" => 2usize,
            "masked_load" | "masked_store" => vals.len() - 1,
            _ => 0,
        };
        let dt = vals[data].1;
        let (et, n) = self.vec_shape(dt)?;
        let etl = self.tl(et)?;
        let ety = etl.sc.ok_or("simd lane of a non-scalar")?;
        let stores = matches!(op, "scatter" | "masked_store");
        let rtl = self.tl(if stores { dt } else { ret })?;
        let out = self.obj(rtl.size.max(1), rtl.align);
        if !stores {
            self.copy(out, ins[data], rtl.size);
        }
        match op {
            "cast_ptr" | "expose_provenance" | "with_exposed_provenance" => {}
            "arith_offset" => {
                let (pt, _) = self.vec_shape(vals[0].1)?;
                let pointee = self.cx.pointee(pt).ok_or("simd_arith_offset of non-pointers")?;
                let sz = self.tl(pointee)?.size;
                for i in 0..n as u32 {
                    let (p, k) = (self.ld(ins[0].at(8 * i), TY_PTR), self.ld(ins[1].at(8 * i), TY_I64));
                    let q = self.wrapping_ptr(p, k, sz);
                    self.st(out.at(8 * i), TY_PTR, q);
                }
            }
            _ => {
                let mask_i = if matches!(op, "gather" | "scatter") { 2 } else { 0 };
                let mshape = self.vec_shape(vals[mask_i].1).ok();
                for i in 0..n {
                    let bit = match mshape {
                        Some((mte, _)) if op != "select_bitmask" => {
                            let ml = self.tl(mte)?;
                            let mty = ml.sc.ok_or("mask lane")?;
                            let (x, z) = (self.ld(ins[mask_i].at(i as u32 * ml.size), mty), self.konst(mty, 0));
                            self.b.cmp_new(OP_ICMP_NE, mty, x, z)
                        }
                        _ => {
                            let byte = self.ld(ins[mask_i].at((i / 8) as u32), TY_I8);
                            let sh = self.tmp(TY_I8);
                            self.b.imm(OP_LSHRI, TY_I8, sh, byte, (i % 8) as u32);
                            let one = self.konst(TY_I8, 1);
                            self.b.bin_new(OP_AND, TY_I8, sh, one)
                        }
                    };
                    let skip = self.b.new_block();
                    self.b.jmp_z(bit, skip);
                    let off = i as u32 * etl.size;
                    match op {
                        "select_bitmask" => {
                            let y = self.ld(ins[1].at(off), ety);
                            self.st(out.at(off), ety, y);
                        }
                        "gather" | "scatter" => {
                            let p = self.ld(ins[1].at(8 * i as u32), TY_PTR);
                            let at = self.deref_slot(p);
                            if op == "gather" {
                                let x = self.ld(at, ety);
                                self.st(out.at(off), ety, x);
                            } else {
                                let x = self.ld(ins[0].at(off), ety);
                                self.st(at, ety, x);
                            }
                        }
                        "masked_load" | "masked_store" => {
                            let base = self.ld(ins[1], TY_PTR);
                            let iv = self.konst(TY_I64, i);
                            let p = self.scaled_ptr(base, iv, etl.size);
                            let at = self.deref_slot(p);
                            if op == "masked_load" {
                                let x = self.ld(at, ety);
                                self.st(out.at(off), ety, x);
                            } else {
                                let x = self.ld(ins[2].at(off), ety);
                                self.st(at, ety, x);
                            }
                        }
                        _ => {}
                    }
                    self.goto(skip);
                    self.b.place(skip);
                }
            }
        }
        Ok(Some(if stores { V::Zst } else { self.load_v(out, &rtl) }))
    }
}
