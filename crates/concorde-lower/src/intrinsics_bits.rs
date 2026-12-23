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
                    let neg = self.b.cmp_new(OP_ICMP_SLT, ty, b, z);
                    let (up, down) = (self.b.new_block(), self.b.new_block());
                    let go_down = if add {
                        neg
                    } else {
                        let one = self.konst(TY_I8, 1);
                        self.b.bin_new(OP_XOR, TY_I8, neg, one)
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
                let code = if signed { OP_ICMP_SLT } else { OP_ICMP_ULT };
                let (lt, gt) = (self.b.cmp_new(code, ty, a, b), self.b.cmp_new(code, ty, b, a));
                Ok(V::Sc(self.b.bin_new(OP_SUB, TY_I8, gt, lt), TY_I8))
            }
            "rotate_left" | "rotate_right" => {
                let (a, b) = (sc(self, 0)?, sc(self, 1)?);
                let (ty, _) = self.cx.tint(vals[0].1).ok_or("int")?;
                let (bty, _) = self.cx.tint(vals[1].1).ok_or("int")?;
                let amt = self.int_conv(b, bty, ty, false);
                if matches!(ty, TY_I32 | TY_I64) {
                    // 1-cycle hardware `ror` (`OP_BITOP sub=3`); `rol(a, k) == ror(a, -k)` because hardware masks
                    // the shift count mod 32/64 (`(-k) & (W-1) == (W - k) & (W-1)` for all `k` including `0`).
                    let sh = if name == "rotate_left" {
                        let neg = self.tmp(ty);
                        self.b.op(OP_NEG, ty, 0, neg, amt, 0);
                        neg
                    } else {
                        amt
                    };
                    let d = self.tmp(ty);
                    self.b.op(OP_BITOP, ty, 3, d, a, sh);
                    Ok(V::Sc(d, ty))
                } else {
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
            }
            "bswap" => {
                let a = sc(self, 0)?;
                let (ty, _) = self.cx.tint(vals[0].1).ok_or("int")?;
                let swapped = self.bswap_scalar(a, ty);
                let (rty, _) = self.cx.tint(ret).unwrap_or((ty, false));
                Ok(V::Sc(self.int_conv(swapped, ty, rty, false), rty))
            }
            "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "bitreverse" => {
                let a = sc(self, 0)?;
                let (ty, _) = self.cx.tint(vals[0].1).ok_or("int")?;
                if ty == TY_I128 {
                    return Err(format!("128-bit `{name}` is not supported yet"));
                }
                let (rty, _) = self.cx.tint(ret).unwrap_or((ty, false));
                // Hardware `OP_BITOP`: sub 0 = clz (I32|I64), sub 1 = rbit (I32|I64). Narrow widths (`I8`/`I16`)
                // widen to `TY_I32` cleanly without loops.
                let (res, res_ty) = match name {
                    "ctlz" | "ctlz_nonzero" => match ty {
                        TY_I32 | TY_I64 => {
                            let d = self.tmp(ty);
                            self.b.op(OP_BITOP, ty, 0, d, a, 0);
                            (d, ty)
                        }
                        TY_I8 | TY_I16 => {
                            let w = self.int_conv(a, ty, TY_I32, false);
                            let lz = self.tmp(TY_I32);
                            self.b.op(OP_BITOP, TY_I32, 0, lz, w, 0);
                            let bias = self.konst(TY_I32, if ty == TY_I8 { 24 } else { 16 });
                            (self.b.bin_new(OP_SUB, TY_I32, lz, bias), TY_I32)
                        }
                        _ => unreachable!(),
                    },
                    "cttz" | "cttz_nonzero" => match ty {
                        TY_I32 | TY_I64 => {
                            let rev = self.tmp(ty);
                            self.b.op(OP_BITOP, ty, 1, rev, a, 0);
                            let d = self.tmp(ty);
                            self.b.op(OP_BITOP, ty, 0, d, rev, 0);
                            (d, ty)
                        }
                        TY_I8 | TY_I16 => {
                            let w = self.int_conv(a, ty, TY_I32, false);
                            // Set the sentinel bit at `width` so `a == 0` yields `8`/`16` instead of `32`.
                            let sentinel = self.konst(TY_I32, if ty == TY_I8 { 1 << 8 } else { 1 << 16 });
                            let w = self.b.bin_new(OP_OR, TY_I32, w, sentinel);
                            let rev = self.tmp(TY_I32);
                            self.b.op(OP_BITOP, TY_I32, 1, rev, w, 0);
                            let d = self.tmp(TY_I32);
                            self.b.op(OP_BITOP, TY_I32, 0, d, rev, 0);
                            (d, TY_I32)
                        }
                        _ => unreachable!(),
                    },
                    _ => match ty {
                        // `bitreverse`
                        TY_I32 | TY_I64 => {
                            let d = self.tmp(ty);
                            self.b.op(OP_BITOP, ty, 1, d, a, 0);
                            (d, ty)
                        }
                        TY_I8 | TY_I16 => {
                            let w = self.int_conv(a, ty, TY_I32, false);
                            let rev = self.tmp(TY_I32);
                            self.b.op(OP_BITOP, TY_I32, 1, rev, w, 0);
                            let sh = self.konst(TY_I32, if ty == TY_I8 { 24 } else { 16 });
                            (self.b.bin_new(OP_LSHR, TY_I32, rev, sh), TY_I32)
                        }
                        _ => unreachable!(),
                    },
                };
                Ok(V::Sc(self.int_conv(res, res_ty, rty, false), rty))
            }
            "ctpop" => {
                let a = sc(self, 0)?;
                let (ty, _) = self.cx.tint(vals[0].1).ok_or("int")?;
                if ty == TY_I128 {
                    return Err(format!("128-bit `{name}` is not supported yet"));
                }
                let x = self.b.slot(ty);
                self.b.copy(ty, x, a);
                let res = self.b.slot(ty);
                let zero = self.konst(ty, 0);
                let one = self.konst(ty, 1);
                self.b.copy(ty, res, zero);
                let (head, body, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.enter(head);
                self.b.jmp_cmp(OP_JMP_NE, ty, x, zero, body);
                self.goto(done);
                self.b.place(body);
                let m = self.b.bin_new(OP_SUB, ty, x, one);
                self.b.bin(OP_AND, ty, x, x, m);
                self.b.bin(OP_ADD, ty, res, res, one);
                self.goto(head);
                self.b.place(done);
                let (rty, _) = self.cx.tint(ret).unwrap_or((ty, false));
                Ok(V::Sc(self.int_conv(res, ty, rty, false), rty))
            }
            _ => return Ok(None),
        };
        r.map(Some)
    }
}
