//! Bit-twiddling and saturating intrinsics.

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use concorde_codegen::opcodes::*;

impl Fx<'_, '_, '_> {
    pub fn intrinsic_bits(&mut self, name: &str, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let sc = |s: &mut Self, i: usize| -> R<concorde_codegen::ir::Slot> {
            let (v, t) = vals[i];
            let ty = s.tl(t)?.sc.ok_or("scalar intrinsic argument")?;
            s.sc(v, ty)
        };
        let r: R<V> = match name {
            "saturating_add" | "saturating_sub" => {
                let (a, b) = (sc(self, 0)?, sc(self, 1)?);
                let (ty, signed) = self.cx.tint(vals[0].1).ok_or("int")?;
                let add = name == "saturating_add";
                let code = match (add, signed) {
                    (true, false) => OP_ADDOVF_U,
                    (true, true) => OP_ADDOVF_S,
                    (false, false) => OP_SUBOVF_U,
                    (false, true) => OP_SUBOVF_S,
                };
                let p = self.b.pair_slot(ty);
                self.b.bin(code, ty, p, a, b);
                let res = self.tmp(ty);
                self.b.copy(ty, res, p);
                let (ok, sat, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                let flag = p + crate::place::tsize(ty);
                self.b.jmp_z(flag, ok);
                self.goto(sat);
                self.b.place(sat);
                let bitsn = crate::expr_ops::bits(ty);
                let (mn, mx): (u64, u64) = if signed {
                    let max = (1u128 << (bitsn - 1)) - 1;
                    ((1u128 << (bitsn - 1)) as u64, max as u64)
                } else {
                    (0, if bitsn == 64 { u64::MAX } else { (1u64 << bitsn) - 1 })
                };
                let (cmn, cmx) = (self.konst(ty, mn), self.konst(ty, mx));
                if signed {
                    // overflow upward when b > 0 for add (or b < 0 for sub).
                    let z = self.konst(ty, 0);
                    let neg = self.tmp(TY_I8);
                    self.b.bin(OP_ICMP_SLT, ty, neg, b, z);
                    let (up, down) = (self.b.new_block(), self.b.new_block());
                    let go_down = if add {
                        neg
                    } else {
                        let n2 = self.tmp(TY_I8);
                        let one = self.konst(TY_I8, 1);
                        self.b.bin(OP_XOR, TY_I8, n2, neg, one);
                        n2
                    };
                    self.b.jmp_nz(go_down, down);
                    self.goto(up);
                    self.b.place(up);
                    self.b.copy(ty, res, cmx);
                    self.goto(done);
                    self.b.place(down);
                    self.b.copy(ty, res, cmn);
                } else {
                    self.b.copy(ty, res, if add { cmx } else { cmn });
                }
                self.goto(done);
                self.b.place(ok);
                self.enter(done);
                Ok(V::Sc(res, ty))
            }
            "three_way_compare" => {
                let (a, b) = (sc(self, 0)?, sc(self, 1)?);
                let (ty, signed) = self.cx.tint(vals[0].1).ok_or("int")?;
                let (lt, gt) = (self.tmp(TY_I8), self.tmp(TY_I8));
                let code = if signed { OP_ICMP_SLT } else { OP_ICMP_ULT };
                self.b.bin(code, ty, lt, a, b);
                self.b.bin(code, ty, gt, b, a);
                let r = self.tmp(TY_I8);
                self.b.bin(OP_SUB, TY_I8, r, gt, lt);
                Ok(V::Sc(r, TY_I8))
            }
            "rotate_left" | "rotate_right" => {
                let (a, b) = (sc(self, 0)?, sc(self, 1)?);
                let (ty, _) = self.cx.tint(vals[0].1).ok_or("int")?;
                let (bty, _) = self.cx.tint(vals[1].1).ok_or("int")?;
                let amt = self.int_conv(b, bty, ty, false);
                let bitsn = self.konst(ty, crate::expr_ops::bits(ty) as u64 - 1);
                let amt = self.b.bin_new(OP_AND, ty, amt, bitsn);
                let (l, r) = if name == "rotate_left" { (OP_SHL, OP_LSHR) } else { (OP_LSHR, OP_SHL) };
                let full = self.konst(ty, crate::expr_ops::bits(ty) as u64);
                let inv = self.b.bin_new(OP_SUB, ty, full, amt);
                let inv = self.b.bin_new(OP_AND, ty, inv, bitsn);
                let x = self.b.bin_new(l, ty, a, amt);
                let y = self.b.bin_new(r, ty, a, inv);
                Ok(V::Sc(self.b.bin_new(OP_OR, ty, x, y), ty))
            }
            "ctpop" | "ctlz" | "cttz" | "ctlz_nonzero" | "cttz_nonzero" | "bswap" | "bitreverse" => {
                let a = sc(self, 0)?;
                let (ty, _) = self.cx.tint(vals[0].1).ok_or("int")?;
                if ty == TY_I128 {
                    return Err(format!("128-bit `{name}` is not supported yet"));
                }
                let bitsn = crate::expr_ops::bits(ty);
                let x = self.b.slot(ty);
                self.b.copy(ty, x, a);
                let res = self.b.slot(ty);
                let zero = self.konst(ty, 0);
                let one = self.konst(ty, 1);
                self.b.copy(ty, res, zero);
                let (head, body, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                match name {
                    "ctpop" => {
                        self.enter(head);
                        self.b.jmp_cmp(OP_JMP_NE, ty, x, zero, body);
                        self.goto(done);
                        self.b.place(body);
                        let m = self.b.bin_new(OP_SUB, ty, x, one);
                        self.b.bin(OP_AND, ty, x, x, m);
                        self.b.bin(OP_ADD, ty, res, res, one);
                        self.goto(head);
                    }
                    "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" => {
                        // Shift until the wanted end bit is set, at most `bits` times.
                        let top = self.konst(ty, 1u64 << (bitsn - 1));
                        let lz = name.starts_with("ctlz");
                        let limit = self.konst(ty, bitsn as u64);
                        self.enter(head);
                        self.b.jmp_cmp(OP_JMP_EQ, ty, res, limit, done);
                        let probe = self.b.bin_new(OP_AND, ty, x, if lz { top } else { one });
                        self.b.jmp_cmp(OP_JMP_EQ, ty, probe, zero, body);
                        self.goto(done);
                        self.b.place(body);
                        if lz {
                            self.b.bin(OP_SHL, ty, x, x, one);
                        } else {
                            self.b.bin(OP_LSHR, ty, x, x, one);
                        }
                        self.b.bin(OP_ADD, ty, res, res, one);
                        self.goto(head);
                    }
                    _ => {
                        // bswap: bytes one at a time; bitreverse: bits one at a time.
                        let (unit, n) = if name == "bswap" { (8u64, bitsn / 8) } else { (1u64, bitsn) };
                        let mask = self.konst(ty, (1u64 << unit) - 1);
                        let cu = self.konst(ty, unit);
                        let i = self.b.slot(ty);
                        self.b.copy(ty, i, zero);
                        let cn = self.konst(ty, n as u64);
                        self.enter(head);
                        self.b.jmp_cmp(OP_JMP_ULT, ty, i, cn, body);
                        self.goto(done);
                        self.b.place(body);
                        self.b.bin(OP_SHL, ty, res, res, cu);
                        let low = self.b.bin_new(OP_AND, ty, x, mask);
                        self.b.bin(OP_OR, ty, res, res, low);
                        self.b.bin(OP_LSHR, ty, x, x, cu);
                        self.b.bin(OP_ADD, ty, i, i, one);
                        self.goto(head);
                    }
                }
                self.b.place(done);
                let (rty, _) = self.cx.tint(ret).unwrap_or((ty, false));
                Ok(V::Sc(self.int_conv(res, ty, rty, false), rty))
            }
            _ => return Ok(None),
        };
        r.map(Some)
    }
}
