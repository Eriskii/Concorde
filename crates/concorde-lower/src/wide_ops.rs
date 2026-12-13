//! The arithmetic intrinsics on `i128`/`u128` (the IR has no 128-bit shifts, divisions or overflow pairs): with-overflow
//! pairs and saturation from the wrapped result and an overflow flag computed as `wide.rs` checks it, shifts and
//! rotations on halves (`shift128`), divisions through libSystem's `__udivti3` & co.

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;

impl Fx<'_, '_, '_> {
    /// `(wrapped l op r, overflowed)` for `op` = `b'a'`dd, `b's'`ub, `b'm'`ul.
    pub fn ovf128(&mut self, op: u8, signed: bool, l: Slot, r: Slot) -> (Slot, Slot) {
        let ty = TY_I128;
        let code = match op {
            b'a' => OP_ADD,
            b's' => OP_SUB,
            _ => OP_MUL,
        };
        let d = self.b.bin_new(code, ty, l, r);
        let z = self.konst128(0);
        let flag = self.tmp(TY_I8);
        match (op, signed) {
            (b'a', false) => self.b.bin(OP_ICMP_ULT, ty, flag, d, l),
            (b's', false) => self.b.bin(OP_ICMP_ULT, ty, flag, l, r),
            (b'a' | b's', true) => {
                let (x, y) = if op == b'a' {
                    (self.b.bin_new(OP_XOR, ty, l, d), self.b.bin_new(OP_XOR, ty, r, d))
                } else {
                    (self.b.bin_new(OP_XOR, ty, l, r), self.b.bin_new(OP_XOR, ty, l, d))
                };
                let m = self.b.bin_new(OP_AND, ty, x, y);
                self.b.bin(OP_ICMP_SLT, ty, flag, m, z);
            }
            (_, false) => {
                // Overflowed iff `l != 0 && d / l != r`.
                let zero8 = self.konst(TY_I8, 0);
                self.b.copy(TY_I8, flag, zero8);
                let done = self.b.new_block();
                self.b.jmp_cmp(OP_JMP_EQ, ty, l, z, done);
                let q = self.libcall128("___udivti3", &[(ty, d), (ty, l)]);
                self.b.bin(OP_ICMP_NE, ty, flag, q, r);
                self.enter(done);
            }
            _ => {
                // The magnitudes' full product: overflow iff it has high bits, or its low half exceeds `i128::MAX`
                // (`2^127` is `i128::MIN` when the result is negative).
                let (ua, sa) = self.abs128(l, z);
                let (ub, sb) = self.abs128(r, z);
                let (lo, hi) = self.carrying_mul_add128(ua, ub, z, z);
                let neg = self.b.bin_new(OP_XOR, TY_I8, sa, sb);
                let one = self.konst(TY_I8, 1);
                self.b.copy(TY_I8, flag, one);
                let done = self.b.new_block();
                self.b.jmp_cmp(OP_JMP_NE, ty, hi, z, done);
                let small = self.b.new_block();
                self.b.jmp_cmp(OP_JMP_SLE, ty, z, lo, small);
                // `lo >= 2^127`: fine only as `-2^127`.
                let mn = self.konst128(1 << 127);
                self.b.jmp_cmp(OP_JMP_NE, ty, lo, mn, done);
                self.b.jmp_z(neg, done);
                self.enter(small);
                let zero8 = self.konst(TY_I8, 0);
                self.b.copy(TY_I8, flag, zero8);
                self.enter(done);
            }
        }
        (d, flag)
    }

    /// The 128-bit forms of the arithmetic intrinsics; `None` for other names or widths.
    pub fn intrinsic128(&mut self, name: &str, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        const NAMES: [&str; 18] = [
            "add_with_overflow",
            "sub_with_overflow",
            "mul_with_overflow",
            "saturating_add",
            "saturating_sub",
            "unchecked_shl",
            "unchecked_shr",
            "rotate_left",
            "rotate_right",
            "unchecked_div",
            "unchecked_rem",
            "exact_div",
            "ctpop",
            "ctlz",
            "ctlz_nonzero",
            "cttz",
            "cttz_nonzero",
            "bswap",
        ];
        if !NAMES.contains(&name) && name != "bitreverse" {
            return Ok(None);
        }
        let Some(&(v0, t0)) = vals.first() else { return Ok(None) };
        let Some((TY_I128, signed)) = self.cx.tint(t0) else { return Ok(None) };
        let ty = TY_I128;
        let a = self.sc(v0, ty)?;
        if vals.len() == 1 {
            return self.bits128(name, a, ret);
        }
        let b = match vals.get(1) {
            Some(&(v, t)) => {
                let (bt, _) = self.cx.tint(t).ok_or("int operand")?;
                let s = self.sc(v, bt)?;
                (s, bt)
            }
            None => return Ok(None),
        };
        Ok(Some(match name {
            "add_with_overflow" | "sub_with_overflow" | "mul_with_overflow" => {
                let (d, f) = self.ovf128(name.as_bytes()[0], signed, a, b.0);
                let rtl = self.tl(ret)?;
                let out = self.obj(rtl.size, rtl.align);
                let (o0, o1) = (self.field_off(&rtl, 0, 0)?, self.field_off(&rtl, 0, 1)?);
                self.st(out.at(o0), ty, d);
                self.st(out.at(o1), TY_I8, f);
                V::Mem(out)
            }
            "saturating_add" | "saturating_sub" => {
                let (d, f) = self.ovf128(name.as_bytes()[11], signed, a, b.0);
                let res = self.tmp(ty);
                self.b.copy(ty, res, d);
                let done = self.b.new_block();
                self.b.jmp_z(f, done);
                let bound = if signed {
                    // Toward the second operand's sign for an add, away from it for a subtract.
                    let z = self.konst128(0);
                    let neg = self.b.cmp_new(OP_ICMP_SLT, ty, b.0, z);
                    let (mx, mn) = (self.konst128(i128::MAX as u128), self.konst128(i128::MIN as u128));
                    let down = self.b.new_block();
                    let go_down = if name == "saturating_add" {
                        neg
                    } else {
                        let one = self.konst(TY_I8, 1);
                        self.b.bin_new(OP_XOR, TY_I8, neg, one)
                    };
                    self.b.copy(ty, res, mx);
                    self.b.jmp_z(go_down, done);
                    self.enter(down);
                    mn
                } else {
                    self.konst128(if name == "saturating_add" { u128::MAX } else { 0 })
                };
                self.b.copy(ty, res, bound);
                self.enter(done);
                V::Sc(res, ty)
            }
            "unchecked_shl" | "unchecked_shr" => V::Sc(self.shift128(name == "unchecked_shl", signed, a, b.0, b.1), ty),
            "rotate_left" | "rotate_right" => {
                let amt = self.int_conv(b.0, b.1, TY_I64, false);
                let m = self.konst(TY_I64, 127);
                let amt = self.b.bin_new(OP_AND, TY_I64, amt, m);
                let full = self.konst(TY_I64, 128);
                let inv = self.b.bin_new(OP_SUB, TY_I64, full, amt);
                let inv = self.b.bin_new(OP_AND, TY_I64, inv, m);
                let left = name == "rotate_left";
                let x = self.shift128(left, false, a, amt, TY_I64);
                let y = self.shift128(!left, false, a, inv, TY_I64);
                V::Sc(self.b.bin_new(OP_OR, ty, x, y), ty)
            }
            "unchecked_div" | "unchecked_rem" | "exact_div" => {
                let f = match (name == "unchecked_rem", signed) {
                    (false, false) => "___udivti3",
                    (false, true) => "___divti3",
                    (true, false) => "___umodti3",
                    (true, true) => "___modti3",
                };
                V::Sc(self.libcall128(f, &[(ty, a), (ty, b.0)]), ty)
            }
            _ => return Ok(None),
        }))
    }

    /// `ctpop`, `ctlz`, `cttz` (and their `_nonzero` forms), `bswap`, `bitreverse` of a 128-bit value from its halves.
    fn bits128(&mut self, name: &str, a: Slot, ret: u32) -> R<Option<V>> {
        if !matches!(name, "ctpop" | "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "bswap" | "bitreverse") {
            return Ok(None);
        }
        let u64t = concorde_ty::consts::ty::UINT0 + 3;
        let (lo, hi) = (self.tmp(TY_I64), self.tmp(TY_I64));
        self.b.copy(TY_I64, lo, a);
        self.b.copy(TY_I64, hi, a + 8);
        let one = |s: &mut Self, n: &str, x: Slot, rt: u32| -> R<Slot> {
            let v = s.intrinsic_bits(n, &[(V::Sc(x, TY_I64), u64t)], rt)?.ok_or("bit intrinsic")?;
            let ty = s.tl(rt)?.sc.ok_or("bit intrinsic result")?;
            s.sc(v, ty)
        };
        let rty = self.tl(ret)?.sc.ok_or("bit intrinsic result")?;
        Ok(Some(match name {
            "ctpop" => {
                let (x, y) = (one(self, name, lo, ret)?, one(self, name, hi, ret)?);
                V::Sc(self.b.bin_new(OP_ADD, rty, x, y), rty)
            }
            "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" => {
                // The count in the half the count starts from, else 64 plus the other half's.
                let lead = name.starts_with("ctlz");
                let (first, second) = if lead { (hi, lo) } else { (lo, hi) };
                let n = if lead { "ctlz" } else { "cttz" };
                let res = self.tmp(rty);
                let z = self.konst(TY_I64, 0);
                let (other, done) = (self.b.new_block(), self.b.new_block());
                self.b.jmp_cmp(OP_JMP_EQ, TY_I64, first, z, other);
                let c = one(self, n, first, ret)?;
                self.b.copy(rty, res, c);
                self.goto(done);
                self.b.place(other);
                let c = one(self, n, second, ret)?;
                let k = self.konst(rty, 64);
                self.b.bin(OP_ADD, rty, res, c, k);
                self.goto(done);
                self.b.place(done);
                V::Sc(res, rty)
            }
            "bswap" | "bitreverse" => {
                let (x, y) = (one(self, name, hi, u64t)?, one(self, name, lo, u64t)?);
                let d = self.b.slot(TY_I128);
                self.b.copy(TY_I64, d, x);
                self.b.copy(TY_I64, d + 8, y);
                V::Sc(d, TY_I128)
            }
            _ => return Ok(None),
        }))
    }
}
