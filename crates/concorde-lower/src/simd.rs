//! `core::intrinsics::simd` on `repr(simd)` vectors (NEON types such as `uint8x16_t`): lane by lane over memory,
//! unrolled (the IR has no vector ops; `-O0` quality is enough).

use crate::R;
use crate::expr::V;
use crate::fx::{Fx, Pl};
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::tycx::Kind;

impl Fx<'_, '_, '_> {
    /// `(element type, lanes)` of a `repr(simd)` vector type (one array field).
    fn lanes(&mut self, t: u32) -> R<(u32, u64)> {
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

    /// `(element type, lanes)` of a vector or an array type (a shuffle's result may be either).
    fn lanes_or_array(&mut self, t: u32) -> R<(u32, u64)> {
        match self.cx.kind_of(t) {
            Kind::Array(e, Some(n)) => Ok((e, n)),
            _ => self.lanes(t),
        }
    }

    fn lane(&mut self, p: Pl, i: u64, esz: u32, ety: u8) -> Slot {
        self.ld(p.at(i as u32 * esz), ety)
    }

    pub fn simd_intrinsic(&mut self, name: &str, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let Some(op) = name.strip_prefix("simd_") else { return Ok(None) };
        if op == "splat" {
            // `simd_splat::<V, T>(value)`: the vector type is the result's.
            let (et, n) = self.lanes(ret)?;
            let etl = self.tl(et)?;
            let rtl = self.tl(ret)?;
            let x = self.sc(vals[0].0, etl.sc.ok_or("simd lane of a non-scalar")?)?;
            let out = self.obj(rtl.size, rtl.align);
            for i in 0..n {
                self.st(out.at(i as u32 * etl.size), etl.sc.unwrap(), x);
            }
            return Ok(Some(self.load_v(out, &rtl)));
        }
        let vt = vals[0].1;
        // The first argument of `simd_select_bitmask` is an integer or byte array mask (`simd_lanes.rs`).
        let (et, n) = match self.lanes(vt) {
            Ok(x) => x,
            Err(e) => return self.simd_lanes(op, vals, ret)?.map_or(Err(e), |v| Ok(Some(v))),
        };
        let etl = self.tl(et)?;
        let (esz, ety) = (etl.size, etl.sc.ok_or("simd lane of a non-scalar")?);
        let signed = self.cx.tint(et).is_some_and(|x| x.1);
        let float = matches!(ety, TY_F32 | TY_F64);
        let vtl = self.tl(vt)?;
        let a = self.v_place(vals[0].0, &vtl);
        let rtl = self.tl(ret)?;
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
                ("div", false) => {
                    if signed {
                        OP_SDIV
                    } else {
                        OP_UDIV
                    }
                }
                ("rem", false) => {
                    if signed {
                        OP_SREM
                    } else {
                        OP_UREM
                    }
                }
                ("shl", false) => OP_SHL,
                ("shr", false) => {
                    if signed {
                        OP_ASHR
                    } else {
                        OP_LSHR
                    }
                }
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
        if let Some(cmp) = op.strip_prefix("").filter(|o| matches!(*o, "eq" | "ne" | "lt" | "le" | "gt" | "ge")) {
            // The result lanes are all ones or zero, in the result vector's element type.
            let b = self.v_place(vals[1].0, &vtl);
            let (rt, _) = self.lanes(ret)?;
            let rl = self.tl(rt)?;
            let (rsz, rty) = (rl.size, rl.sc.ok_or("simd mask lane")?);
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
        match op {
            "extract" | "extract_dyn" => {
                // Lane `idx` (a `u32`, constant or not) read through the vector's address.
                let idx = self.sc(vals[1].0, TY_I32)?;
                let i64_ = self.int_conv(idx, TY_I32, TY_I64, false);
                let base = self.addr_as(a, crate::coro_live::EV_USE);
                let p = self.scaled_ptr(base, i64_, esz);
                let d = self.tmp(ety);
                self.b.load(ety, d, p, 0);
                return Ok(Some(V::Sc(d, ety)));
            }
            "insert" | "insert_dyn" => {
                let idx = self.sc(vals[1].0, TY_I32)?;
                let x = self.sc(vals[2].0, ety)?;
                let out = self.obj(vtl.size, vtl.align);
                self.copy(out, a, vtl.size);
                let i64_ = self.int_conv(idx, TY_I32, TY_I64, false);
                let base = self.addr_as(out, crate::coro_live::EV_PART);
                let p = self.scaled_ptr(base, i64_, esz);
                self.b.store(ety, p, x, 0);
                return Ok(Some(self.load_v(out, &vtl)));
            }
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
                let (yt, _) = self.lanes(vals[1].1)?;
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
                let (_, rn) = self.lanes_or_array(ret)?;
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
                let (rt, _) = self.lanes(ret)?;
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
                            "add" => {
                                if float {
                                    OP_FADD
                                } else {
                                    OP_ADD
                                }
                            }
                            "mul" => {
                                if float {
                                    OP_FMUL
                                } else {
                                    OP_MUL
                                }
                            }
                            "and" | "all" => OP_AND,
                            "or" | "any" => OP_OR,
                            _ => OP_XOR,
                        };
                        self.b.bin(code, ety, acc, acc, x);
                    }
                    "max" | "min" if float => {
                        // `f32::max`'s rule (a NaN lane is ignored), as LLVM's `fmaxnm` reduction.
                        let r = self.lane_fmax(red == "max", ety, acc, x);
                        self.b.copy(ety, acc, r);
                    }
                    "max" | "min" => {
                        let keep = self.b.new_block();
                        let code = match (red, signed) {
                            ("max", true) => OP_JMP_SLE,
                            ("max", false) => OP_JMP_ULE,
                            (_, true) => OP_JMP_SLE,
                            _ => OP_JMP_ULE,
                        };
                        // max: keep acc when x <= acc; min: keep acc when acc <= x.
                        if red == "max" {
                            self.b.jmp_cmp(code, ety, x, acc, keep);
                        } else {
                            self.b.jmp_cmp(code, ety, acc, x, keep);
                        }
                        self.b.copy(ety, acc, x);
                        self.enter(keep);
                    }
                    _ => return Err(format!("simd reduction `{red}` is not supported yet")),
                }
            }
            if matches!(red, "all" | "any") {
                // Mask lanes are all ones or zero: the result is a `bool`.
                let z = self.konst(ety, 0);
                let d = self.tmp(TY_I8);
                self.b.bin(OP_ICMP_NE, ety, d, acc, z);
                return Ok(Some(V::Sc(d, TY_I8)));
            }
            return Ok(Some(V::Sc(acc, ety)));
        }
        if let Some(v) = self.simd_lanes(op, vals, ret)? {
            return Ok(Some(v));
        }
        Err(format!("simd intrinsic `simd_{op}` is not supported yet"))
    }
}
