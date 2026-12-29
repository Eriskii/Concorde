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
        if self.cx.target.arch == concorde_load::Arch::Aarch64
            && let ("fma", TY_F32 | TY_F64, &[a, b, acc]) = (c, fty, args)
        {
            let sz = if fty == TY_F64 { 8 } else { 4 };
            let pair = self.b.slot_bytes(sz * 2, sz);
            self.b.copy(fty, pair, a);
            self.b.copy(fty, pair + sz, b);
            let d = self.tmp(fty);
            self.b.op(OP_MADD, fty, 0, d, pair, acc);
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
        // Pure 64-bit SWAR fast path for `simd_saturating_add` / `simd_saturating_sub` on 8B/16B/32B integer vectors
        // (`u8`/`i8`, `u16`/`i16`, `u32`/`i32`) — eliminates 16-lane scalar byte loops (`base64-simd`, `uuid-simd`,
        // `encoding_rs`), shrinking `vqsubq_u8` from ~300 scalar instructions to ~24 branchless register ops!
        if matches!(op, "saturating_add" | "saturating_sub")
            && et == rt
            && rtl.size >= 8
            && rtl.size % 8 == 0
            && matches!(retl.size, 1 | 2 | 4)
            && let Some((_, signed)) = self.cx.tint(et)
        {
            if self.cx.target.arch == concorde_load::Arch::Aarch64
                && rtl.size == 16
                && let Some(sz) = Self::neon_sz_bits(retl.size)
            {
                let base = match (op == "saturating_sub", signed) {
                    (false, true) => 0x4E21_0C00,  // sqadd
                    (false, false) => 0x6E21_0C00, // uqadd
                    (true, true) => 0x4E21_2C00,   // sqsub
                    (true, false) => 0x6E21_2C00,  // uqsub
                };
                return Ok(Some(self.emit_neon_bin16(ins[0], ins[1], base | sz, &rtl)));
            }
            return Ok(Some(self.simd_saturating_swar(ins[0], ins[1], &rtl, retl.size, signed, op == "saturating_sub")));
        }
        // Native 16B ARM64 NEON float `fabs`/`fsqrt`/`fmax`/`fmin` (`glam::f32::neon`!).
        if self.cx.target.arch == concorde_load::Arch::Aarch64
            && et == rt
            && rtl.size == 16
            && matches!(rty, TY_F32 | TY_F64)
        {
            let fsz = if rty == TY_F64 { 1u32 << 22 } else { 0 };
            match op {
                "fabs" => return Ok(Some(self.emit_neon_un16(ins[0], 0x4EA0_F800 | fsz, &rtl))),
                "fsqrt" => return Ok(Some(self.emit_neon_un16(ins[0], 0x6EA1_F800 | fsz, &rtl))),
                "fmax" => return Ok(Some(self.emit_neon_bin16(ins[0], ins[1], 0x4E21_F400 | fsz, &rtl))),
                "fmin" => return Ok(Some(self.emit_neon_bin16(ins[0], ins[1], 0x4EA1_F400 | fsz, &rtl))),
                _ => {}
            }
        }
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
            (1, 32) => {
                let swar16 = |fx: &mut Self, base: u32| -> Slot {
                    let lo = fx.ld(m.at(base), TY_I64);
                    let hi = fx.ld(m.at(base + 8), TY_I64);
                    let b_lo = bitmask_u8x8(fx, lo);
                    let b_hi = bitmask_u8x8(fx, hi);
                    let b_hi_sh = fx.tmp(TY_I64);
                    fx.b.imm(OP_SHLI, TY_I64, b_hi_sh, b_hi, 8);
                    fx.b.bin_new(OP_OR, TY_I64, b_lo, b_hi_sh)
                };
                let lo16 = swar16(self, 0);
                let hi16 = swar16(self, 16);
                let hi16_sh = self.tmp(TY_I64);
                self.b.imm(OP_SHLI, TY_I64, hi16_sh, hi16, 16);
                self.b.bin_new(OP_OR, TY_I64, lo16, hi16_sh)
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

    /// Branchless 64-bit SWAR `simd_saturating_add` / `simd_saturating_sub` for packed `u8`/`i8`, `u16`/`i16`, and
    /// `u32`/`i32` lanes in 8B/16B/32B vectors (zero per-lane stack byte loops, zero conditional branches).
    fn simd_saturating_swar(
        &mut self,
        ap: Pl,
        bp: Pl,
        rtl: &crate::ty::TL,
        esz: u32,
        signed: bool,
        is_sub: bool,
    ) -> V {
        let (hi_val, sh): (u64, u32) = match esz {
            1 => (0x8080_8080_8080_8080, 7),
            2 => (0x8000_8000_8000_8000, 15),
            _ => (0x8000_0000_8000_0000, 31),
        };
        let hi = self.konst(TY_I64, hi_val);
        let lo = self.konst(TY_I64, !hi_val);
        let all1 = self.konst(TY_I64, u64::MAX);
        let out = self.obj(rtl.size, rtl.align);
        let words = rtl.size / 8;

        let expand_msb_mask = |fx: &mut Self, msb: Slot| -> Slot {
            let lsb = fx.tmp(TY_I64);
            fx.b.imm(OP_LSHRI, TY_I64, lsb, msb, sh);
            let low = fx.b.bin_new(OP_SUB, TY_I64, msb, lsb);
            fx.b.bin_new(OP_OR, TY_I64, msb, low)
        };

        for w in 0..words {
            let a = self.ld(ap.at(w * 8), TY_I64);
            let b = self.ld(bp.at(w * 8), TY_I64);
            let res = match (signed, is_sub) {
                (false, false) => {
                    // Unsigned saturating add: `raw | sat_mask`.
                    let alo = self.b.bin_new(OP_AND, TY_I64, a, lo);
                    let blo = self.b.bin_new(OP_AND, TY_I64, b, lo);
                    let s = self.b.bin_new(OP_ADD, TY_I64, alo, blo);
                    let ab_and = self.b.bin_new(OP_AND, TY_I64, a, b);
                    let ab_or = self.b.bin_new(OP_OR, TY_I64, a, b);
                    let carry_mid = self.b.bin_new(OP_AND, TY_I64, ab_or, s);
                    let carry = self.b.bin_new(OP_OR, TY_I64, ab_and, carry_mid);
                    let ovf = self.b.bin_new(OP_AND, TY_I64, carry, hi);
                    let sat_mask = expand_msb_mask(self, ovf);
                    let ab_xor = self.b.bin_new(OP_XOR, TY_I64, a, b);
                    let ab_xor_hi = self.b.bin_new(OP_AND, TY_I64, ab_xor, hi);
                    let raw = self.b.bin_new(OP_XOR, TY_I64, s, ab_xor_hi);
                    self.b.bin_new(OP_OR, TY_I64, raw, sat_mask)
                }
                (false, true) => {
                    // Unsigned saturating sub: `raw & ge_mask`.
                    let ahi = self.b.bin_new(OP_OR, TY_I64, a, hi);
                    let blo = self.b.bin_new(OP_AND, TY_I64, b, lo);
                    let d = self.b.bin_new(OP_SUB, TY_I64, ahi, blo);
                    let not_b = self.b.bin_new(OP_XOR, TY_I64, b, all1);
                    let a_not_b = self.b.bin_new(OP_AND, TY_I64, a, not_b);
                    let ab_xor = self.b.bin_new(OP_XOR, TY_I64, a, b);
                    let eq_msb = self.b.bin_new(OP_XOR, TY_I64, ab_xor, all1);
                    let eq_ge = self.b.bin_new(OP_AND, TY_I64, eq_msb, d);
                    let ge_any = self.b.bin_new(OP_OR, TY_I64, a_not_b, eq_ge);
                    let ge_bit = self.b.bin_new(OP_AND, TY_I64, ge_any, hi);
                    let ge_mask = expand_msb_mask(self, ge_bit);
                    let d_lo = self.b.bin_new(OP_AND, TY_I64, d, lo);
                    let a_not_b_d = self.b.bin_new(OP_AND, TY_I64, a_not_b, d);
                    let top = self.b.bin_new(OP_AND, TY_I64, a_not_b_d, hi);
                    let raw = self.b.bin_new(OP_OR, TY_I64, d_lo, top);
                    self.b.bin_new(OP_AND, TY_I64, raw, ge_mask)
                }
                (true, false) => {
                    // Signed saturating add: `(sum & !ovf_mask) | (sat_val & ovf_mask)`.
                    let alo = self.b.bin_new(OP_AND, TY_I64, a, lo);
                    let blo = self.b.bin_new(OP_AND, TY_I64, b, lo);
                    let s = self.b.bin_new(OP_ADD, TY_I64, alo, blo);
                    let ab_xor = self.b.bin_new(OP_XOR, TY_I64, a, b);
                    let ab_xor_hi = self.b.bin_new(OP_AND, TY_I64, ab_xor, hi);
                    let sum = self.b.bin_new(OP_XOR, TY_I64, s, ab_xor_hi);
                    let same_sign = self.b.bin_new(OP_XOR, TY_I64, ab_xor, all1);
                    let sum_diff_a = self.b.bin_new(OP_XOR, TY_I64, sum, a);
                    let ovf_raw = self.b.bin_new(OP_AND, TY_I64, same_sign, sum_diff_a);
                    let ovf = self.b.bin_new(OP_AND, TY_I64, ovf_raw, hi);
                    let ovf_mask = expand_msb_mask(self, ovf);
                    let a_sign = self.b.bin_new(OP_AND, TY_I64, a, hi);
                    let a_neg = self.tmp(TY_I64);
                    self.b.imm(OP_LSHRI, TY_I64, a_neg, a_sign, sh);
                    let sat_val = self.b.bin_new(OP_ADD, TY_I64, lo, a_neg);
                    let not_ovf = self.b.bin_new(OP_XOR, TY_I64, ovf_mask, all1);
                    let keep = self.b.bin_new(OP_AND, TY_I64, sum, not_ovf);
                    let clamp = self.b.bin_new(OP_AND, TY_I64, sat_val, ovf_mask);
                    self.b.bin_new(OP_OR, TY_I64, keep, clamp)
                }
                (true, true) => {
                    // Signed saturating sub: `(diff & !ovf_mask) | (sat_val & ovf_mask)`.
                    let ahi = self.b.bin_new(OP_OR, TY_I64, a, hi);
                    let blo = self.b.bin_new(OP_AND, TY_I64, b, lo);
                    let d = self.b.bin_new(OP_SUB, TY_I64, ahi, blo);
                    let ab_xor = self.b.bin_new(OP_XOR, TY_I64, a, b);
                    let t1 = self.b.bin_new(OP_XOR, TY_I64, d, ab_xor);
                    let t2 = self.b.bin_new(OP_XOR, TY_I64, t1, hi);
                    let top = self.b.bin_new(OP_AND, TY_I64, t2, hi);
                    let d_lo = self.b.bin_new(OP_AND, TY_I64, d, lo);
                    let diff = self.b.bin_new(OP_OR, TY_I64, d_lo, top);
                    let diff_a = self.b.bin_new(OP_XOR, TY_I64, diff, a);
                    let ovf_raw = self.b.bin_new(OP_AND, TY_I64, ab_xor, diff_a);
                    let ovf = self.b.bin_new(OP_AND, TY_I64, ovf_raw, hi);
                    let ovf_mask = expand_msb_mask(self, ovf);
                    let a_sign = self.b.bin_new(OP_AND, TY_I64, a, hi);
                    let a_neg = self.tmp(TY_I64);
                    self.b.imm(OP_LSHRI, TY_I64, a_neg, a_sign, sh);
                    let sat_val = self.b.bin_new(OP_ADD, TY_I64, lo, a_neg);
                    let not_ovf = self.b.bin_new(OP_XOR, TY_I64, ovf_mask, all1);
                    let keep = self.b.bin_new(OP_AND, TY_I64, diff, not_ovf);
                    let clamp = self.b.bin_new(OP_AND, TY_I64, sat_val, ovf_mask);
                    self.b.bin_new(OP_OR, TY_I64, keep, clamp)
                }
            };
            self.st(out.at(w * 8), TY_I64, res);
        }
        self.load_v(out, rtl)
    }
}

#[cfg(test)]
mod tests {
    /// Exhaustively validates all 4 SWAR saturating arithmetic formulas (`u8/i8` over ALL `65,536` pairs +
    /// `u16/i16` and `u32/i32` boundary matrices) matching `simd_saturating_swar` instruction-for-instruction.
    #[test]
    fn wave122d_swar_saturating_add_sub_exact() {
        let eval = |a: u64, b: u64, esz: u32, signed: bool, is_sub: bool| -> u64 {
            let (hi, sh): (u64, u32) = match esz {
                1 => (0x8080_8080_8080_8080, 7),
                2 => (0x8000_8000_8000_8000, 15),
                _ => (0x8000_0000_8000_0000, 31),
            };
            let lo = !hi;
            let expand = |msb: u64| msb | msb.wrapping_sub(msb >> sh);
            match (signed, is_sub) {
                (false, false) => {
                    let s = (a & lo).wrapping_add(b & lo);
                    let ovf = ((a & b) | ((a | b) & s)) & hi;
                    let raw = s ^ ((a ^ b) & hi);
                    raw | expand(ovf)
                }
                (false, true) => {
                    let d = (a | hi).wrapping_sub(b & lo);
                    let not_b = !b;
                    let a_not_b = a & not_b;
                    let ge_bit = (a_not_b | (!(a ^ b) & d)) & hi;
                    let raw = (d & lo) | ((a_not_b & d) & hi);
                    raw & expand(ge_bit)
                }
                (true, false) => {
                    let s = (a & lo).wrapping_add(b & lo);
                    let sum = s ^ ((a ^ b) & hi);
                    let ovf = (!(a ^ b) & (sum ^ a)) & hi;
                    let ovf_mask = expand(ovf);
                    let sat_val = lo.wrapping_add((a & hi) >> sh);
                    (sum & !ovf_mask) | (sat_val & ovf_mask)
                }
                (true, true) => {
                    let d = (a | hi).wrapping_sub(b & lo);
                    let diff = (d & lo) | ((d ^ a ^ b ^ hi) & hi);
                    let ovf = ((a ^ b) & (diff ^ a)) & hi;
                    let ovf_mask = expand(ovf);
                    let sat_val = lo.wrapping_add((a & hi) >> sh);
                    (diff & !ovf_mask) | (sat_val & ovf_mask)
                }
            }
        };

        // 1. Exhaustive check over ALL 65,536 (a, b) byte pairs packed 8 lanes at a time (adjacent cross-lane carry test!).
        for a0 in 0u16..=255 {
            for b_chunk in (0u16..=255).step_by(8) {
                let mut av = 0u64;
                let mut bv = 0u64;
                let (mut exp_ua, mut exp_us, mut exp_sa, mut exp_ss) = (0u64, 0u64, 0u64, 0u64);
                for k in 0u32..8 {
                    let ax = (a0.wrapping_add((k as u16) * 37) & 0xff) as u8;
                    let bx = (b_chunk + k as u16) as u8;
                    let shift = k * 8;
                    av |= (ax as u64) << shift;
                    bv |= (bx as u64) << shift;
                    exp_ua |= (ax.saturating_add(bx) as u64) << shift;
                    exp_us |= (ax.saturating_sub(bx) as u64) << shift;
                    exp_sa |= ((ax as i8).saturating_add(bx as i8) as u8 as u64) << shift;
                    exp_ss |= ((ax as i8).saturating_sub(bx as i8) as u8 as u64) << shift;
                }
                assert_eq!(eval(av, bv, 1, false, false), exp_ua, "u8 sat_add");
                assert_eq!(eval(av, bv, 1, false, true), exp_us, "u8 sat_sub");
                assert_eq!(eval(av, bv, 1, true, false), exp_sa, "i8 sat_add");
                assert_eq!(eval(av, bv, 1, true, true), exp_ss, "i8 sat_sub");
            }
        }

        // 2. Boundary matrix for u16/i16 (4 lanes) and u32/i32 (2 lanes).
        let edge16: [u16; 10] = [0, 1, 2, 0x7ffe, 0x7fff, 0x8000, 0x8001, 0xfffe, 0xffff, 0x3456];
        for &a0 in &edge16 {
            for &b0 in &edge16 {
                let av = (a0 as u64)
                    | ((a0.wrapping_add(1) as u64) << 16)
                    | (((!a0) as u64) << 32)
                    | ((0x8000u64) << 48);
                let bv = (b0 as u64)
                    | ((b0.wrapping_sub(1) as u64) << 16)
                    | ((b0 as u64) << 32)
                    | ((0x7fffu64) << 48);
                let (mut exp_ua, mut exp_us, mut exp_sa, mut exp_ss) = (0u64, 0u64, 0u64, 0u64);
                for k in 0..4 {
                    let ax = ((av >> (k * 16)) & 0xffff) as u16;
                    let bx = ((bv >> (k * 16)) & 0xffff) as u16;
                    exp_ua |= (ax.saturating_add(bx) as u64) << (k * 16);
                    exp_us |= (ax.saturating_sub(bx) as u64) << (k * 16);
                    exp_sa |= ((ax as i16).saturating_add(bx as i16) as u16 as u64) << (k * 16);
                    exp_ss |= ((ax as i16).saturating_sub(bx as i16) as u16 as u64) << (k * 16);
                }
                assert_eq!(eval(av, bv, 2, false, false), exp_ua, "u16 sat_add");
                assert_eq!(eval(av, bv, 2, false, true), exp_us, "u16 sat_sub");
                assert_eq!(eval(av, bv, 2, true, false), exp_sa, "i16 sat_add");
                assert_eq!(eval(av, bv, 2, true, true), exp_ss, "i16 sat_sub");
            }
        }

        let edge32: [u32; 9] = [0, 1, 2, 0x7fff_fffe, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, 0xffff_fffe, 0xffff_ffff];
        for &a0 in &edge32 {
            for &b0 in &edge32 {
                let av = (a0 as u64) | (((!a0) as u64) << 32);
                let bv = (b0 as u64) | ((b0.wrapping_add(1) as u64) << 32);
                let (a1, b1) = ((!a0), b0.wrapping_add(1));
                let exp_ua = (a0.saturating_add(b0) as u64) | ((a1.saturating_add(b1) as u64) << 32);
                let exp_us = (a0.saturating_sub(b0) as u64) | ((a1.saturating_sub(b1) as u64) << 32);
                let exp_sa = ((a0 as i32).saturating_add(b0 as i32) as u32 as u64)
                    | (((a1 as i32).saturating_add(b1 as i32) as u32 as u64) << 32);
                let exp_ss = ((a0 as i32).saturating_sub(b0 as i32) as u32 as u64)
                    | (((a1 as i32).saturating_sub(b1 as i32) as u32 as u64) << 32);
                assert_eq!(eval(av, bv, 4, false, false), exp_ua, "u32 sat_add");
                assert_eq!(eval(av, bv, 4, false, true), exp_us, "u32 sat_sub");
                assert_eq!(eval(av, bv, 4, true, false), exp_sa, "i32 sat_add");
                assert_eq!(eval(av, bv, 4, true, true), exp_ss, "i32 sat_sub");
            }
        }
    }
}
