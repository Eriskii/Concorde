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

    fn lane(&mut self, p: Pl, i: u64, esz: u32, ety: u8) -> Slot {
        self.ld(p.at(i as u32 * esz), ety)
    }

    pub fn simd_intrinsic(&mut self, name: &str, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let Some(op) = name.strip_prefix("simd_") else { return Ok(None) };
        let vt = vals[0].1;
        let (et, n) = self.lanes(vt)?;
        let etl = self.tl(et)?;
        let (esz, ety) = (etl.size, etl.sc.ok_or("simd lane of a non-scalar")?);
        let signed = self.tint(et).is_some_and(|x| x.1);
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
        if let Some(red) = op.strip_prefix("reduce_") {
            let red = red.trim_end_matches("_ordered").trim_end_matches("_unordered");
            let acc = self.tmp(ety);
            let first = self.lane(a, 0, esz, ety);
            self.b.copy(ety, acc, first);
            for i in 1..n {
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
        Err(format!("simd intrinsic `simd_{op}` is not supported yet"))
    }
}
