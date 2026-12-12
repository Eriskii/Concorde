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
    fn vec_shape(&mut self, t: u32) -> R<(u32, u64)> {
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
    fn lane_libm(&mut self, c: &str, fty: u8, args: &[Slot]) -> Slot {
        let imp = self.b.m.import(&format!("_{c}{}", if fty == TY_F32 { "f" } else { "" }));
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
            "fmax" => Some("fmax"),
            "fmin" => Some("fmin"),
            _ => None,
        };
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
        let mut ins = vec![];
        for &(v, t) in vals {
            let tl = self.tl(t)?;
            ins.push(self.v_place(v, &tl));
        }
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
    /// as an array).
    fn simd_bitmask(&mut self, m: Pl, et: u32, n: u64, ret: u32) -> R<V> {
        let etl = self.tl(et)?;
        let ety = etl.sc.ok_or("bitmask lane")?;
        let rtl = self.tl(ret)?;
        if n > 64 {
            return Err(format!("simd_bitmask of {n} lanes"));
        }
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
        let out = self.obj(rtl.size.max(8), rtl.align);
        self.st(out, TY_I64, acc);
        Ok(self.load_v(out, &rtl))
    }
}

impl Fx<'_, '_, '_> {
    /// `fmax(a, b)` / `fmin(a, b)` of two float lanes (libm: a NaN operand yields the other).
    pub fn lane_fmax(&mut self, max: bool, fty: u8, a: Slot, b: Slot) -> Slot {
        self.lane_libm(if max { "fmax" } else { "fmin" }, fty, &[a, b])
    }
}
