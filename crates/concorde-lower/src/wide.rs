//! 128-bit integer arithmetic with Rust's checks: add, subtract and multiply with overflow tests on 64-bit limbs,
//! division and remainder through compiler-rt's libcalls in libSystem (`__udivti3` and friends; it has no
//! `__muloti4` or 128-bit shift helpers), shifts on halves.

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use concorde_check::ast::k;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;

impl Fx<'_, '_, '_> {
    /// A 128-bit constant (the IR's `Const` has no 128-bit form: two words).
    pub fn konst128(&mut self, v: u128) -> Slot {
        let d = self.b.slot(TY_I128);
        let (lo, hi) = (self.konst(TY_I64, v as u64), self.konst(TY_I64, (v >> 64) as u64));
        self.b.copy(TY_I64, d, lo);
        self.b.copy(TY_I64, d + 8, hi);
        d
    }

    pub fn libcall128(&mut self, name: &str, args: &[(u8, Slot)]) -> Slot {
        let imp = self.b.m.import(name);
        self.b.call_ext(imp, args, Some(TY_I128)).unwrap()
    }

    /// `l op r` for `i128`/`u128`, with the panics of debug builds.
    pub fn arith128(&mut self, op: u32, signed: bool, l: Slot, r: Slot) -> R<V> {
        let ty = TY_I128;
        let d = self.tmp(ty);
        match op {
            // Without overflow checks (`Cx::ovf`): wrapping (the low 128 bits of the product are the same signed or not).
            k::B_ADD | k::B_SUB | k::B_MUL if !self.cx.ovf => {
                let code = match op {
                    k::B_ADD => OP_ADD,
                    k::B_SUB => OP_SUB,
                    _ => OP_MUL,
                };
                self.b.bin(code, ty, d, l, r);
            }
            k::B_ADD | k::B_SUB => {
                let add = op == k::B_ADD;
                self.b.bin(if add { OP_ADD } else { OP_SUB }, ty, d, l, r);
                let lang =
                    if add { "panic_const::panic_const_add_overflow" } else { "panic_const::panic_const_sub_overflow" };
                let pb = self.panic_block(lang, &[]);
                if signed {
                    // Overflow iff the operands' signs force the result's: add `(l ^ d) & (r ^ d)`,
                    // subtract `(l ^ r) & (l ^ d)` is negative.
                    let (x, y) = if add {
                        (self.b.bin_new(OP_XOR, ty, l, d), self.b.bin_new(OP_XOR, ty, r, d))
                    } else {
                        (self.b.bin_new(OP_XOR, ty, l, r), self.b.bin_new(OP_XOR, ty, l, d))
                    };
                    let m = self.b.bin_new(OP_AND, ty, x, y);
                    let z = self.konst128(0);
                    self.b.jmp_cmp(OP_JMP_SLT, ty, m, z, pb);
                } else if add {
                    self.b.jmp_cmp(OP_JMP_ULT, ty, d, l, pb);
                } else {
                    self.b.jmp_cmp(OP_JMP_ULT, ty, l, r, pb);
                }
            }
            k::B_MUL => {
                let pb = self.panic_block("panic_const::panic_const_mul_overflow", &[]);
                if signed {
                    // The magnitudes' full product (libSystem has no `__muloti4`): overflow iff it has high bits,
                    // or exceeds `i128::MAX` (`i128::MIN` when the result is negative).
                    let z = self.konst128(0);
                    let (ua, sa) = self.abs128(l, z);
                    let (ub, sb) = self.abs128(r, z);
                    let (lo, hi) = self.carrying_mul_add128(ua, ub, z, z);
                    self.b.jmp_cmp(OP_JMP_NE, ty, hi, z, pb);
                    let neg = self.b.bin_new(OP_XOR, TY_I8, sa, sb);
                    let fits = self.b.new_block();
                    self.b.jmp_cmp(OP_JMP_SLE, ty, z, lo, fits);
                    // `lo >= 2^127`: only `-2^127` with a negative result.
                    let mn = self.konst128(1 << 127);
                    self.b.jmp_cmp(OP_JMP_NE, ty, lo, mn, pb);
                    self.b.jmp_z(neg, pb);
                    self.enter(fits);
                    self.b.copy(ty, d, lo);
                    let pos = self.b.new_block();
                    self.b.jmp_z(neg, pos);
                    self.b.op(OP_NEG, ty, 0, d, lo, 0);
                    self.enter(pos);
                } else {
                    // `l * r` wrapped; it overflowed iff `l != 0 && d / l != r`.
                    self.b.bin(OP_MUL, ty, d, l, r);
                    let z = self.konst128(0);
                    let ok = self.b.new_block();
                    self.b.jmp_cmp(OP_JMP_EQ, ty, l, z, ok);
                    let q = self.libcall128("___udivti3", &[(ty, d), (ty, l)]);
                    self.b.jmp_cmp(OP_JMP_NE, ty, q, r, pb);
                    self.enter(ok);
                }
            }
            k::B_DIV | k::B_REM => {
                let div = op == k::B_DIV;
                let z = self.konst128(0);
                let lang =
                    if div { "panic_const::panic_const_div_by_zero" } else { "panic_const::panic_const_rem_by_zero" };
                let pb = self.panic_block(lang, &[]);
                self.b.jmp_cmp(OP_JMP_EQ, ty, r, z, pb);
                if signed {
                    let m1 = self.konst128(u128::MAX);
                    let ok = self.b.new_block();
                    self.b.jmp_cmp(OP_JMP_NE, ty, r, m1, ok);
                    let mn = self.konst128(1 << 127);
                    let lang = if div {
                        "panic_const::panic_const_div_overflow"
                    } else {
                        "panic_const::panic_const_rem_overflow"
                    };
                    let pb = self.panic_block(lang, &[]);
                    self.b.jmp_cmp(OP_JMP_EQ, ty, l, mn, pb);
                    self.enter(ok);
                }
                let name = match (div, signed) {
                    (true, false) => "___udivti3",
                    (true, true) => "___divti3",
                    (false, false) => "___umodti3",
                    (false, true) => "___modti3",
                };
                let v = self.libcall128(name, &[(ty, l), (ty, r)]);
                self.b.copy(ty, d, v);
            }
            _ => return Err(format!("128-bit operator {op}")),
        }
        Ok(V::Sc(d, ty))
    }

    /// `(|x|, x < 0)` of a signed 128-bit value (`z` is a zero).
    pub fn abs128(&mut self, x: Slot, z: Slot) -> (Slot, Slot) {
        let neg = self.b.cmp_new(OP_ICMP_SLT, TY_I128, x, z);
        let u = self.b.slot(TY_I128);
        self.b.copy(TY_I128, u, x);
        let done = self.b.new_block();
        self.b.jmp_z(neg, done);
        self.b.op(OP_NEG, TY_I128, 0, u, x, 0);
        self.enter(done);
        (u, neg)
    }

    /// `l << r` / `l >> r` for a 128-bit `l` (the amount already checked to be below 128), on 64-bit halves
    /// (libSystem has no `__ashlti3` and friends).
    pub fn shift128(&mut self, left: bool, signed: bool, l: Slot, r: Slot, rty: u8) -> Slot {
        let n = if rty == TY_I128 {
            let h = self.tmp(TY_I64);
            self.b.copy(TY_I64, h, r);
            h
        } else {
            self.int_conv(r, rty, TY_I64, false)
        };
        let (lo, hi) = (self.tmp(TY_I64), self.tmp(TY_I64));
        self.b.copy(TY_I64, lo, l);
        self.b.copy(TY_I64, hi, l + 8);
        let (ol, oh) = (self.tmp(TY_I64), self.tmp(TY_I64));
        let c64 = self.konst(TY_I64, 64);
        let (big, small, zero, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
        let z = self.konst(TY_I64, 0);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, n, z, zero);
        self.b.jmp_cmp(OP_JMP_ULE, TY_I64, c64, n, big);
        self.b.br(small);
        // 0 < n < 64: bits cross between the halves.
        self.b.place(small);
        let m = self.b.bin_new(OP_SUB, TY_I64, c64, n);
        if left {
            let a = self.b.bin_new(OP_SHL, TY_I64, hi, n);
            let b = self.b.bin_new(OP_LSHR, TY_I64, lo, m);
            self.b.bin(OP_OR, TY_I64, oh, a, b);
            self.b.bin(OP_SHL, TY_I64, ol, lo, n);
        } else {
            let a = self.b.bin_new(OP_LSHR, TY_I64, lo, n);
            let b = self.b.bin_new(OP_SHL, TY_I64, hi, m);
            self.b.bin(OP_OR, TY_I64, ol, a, b);
            self.b.bin(if signed { OP_ASHR } else { OP_LSHR }, TY_I64, oh, hi, n);
        }
        self.b.br(done);
        // 64 <= n < 128: one half moves to the other.
        self.b.place(big);
        let k = self.b.bin_new(OP_SUB, TY_I64, n, c64);
        if left {
            self.b.bin(OP_SHL, TY_I64, oh, lo, k);
            self.b.copy(TY_I64, ol, z);
        } else {
            let s = if signed { OP_ASHR } else { OP_LSHR };
            self.b.bin(s, TY_I64, ol, hi, k);
            if signed {
                let c63 = self.konst(TY_I64, 63);
                self.b.bin(OP_ASHR, TY_I64, oh, hi, c63);
            } else {
                self.b.copy(TY_I64, oh, z);
            }
        }
        self.b.br(done);
        self.b.place(zero);
        self.b.copy(TY_I64, ol, lo);
        self.b.copy(TY_I64, oh, hi);
        self.enter(done);
        self.join(ol, oh)
    }

    fn half(&mut self, x: Slot, high: bool) -> Slot {
        let h = self.tmp(TY_I64);
        self.b.copy(TY_I64, h, if high { x + 8 } else { x });
        self.int_conv(h, TY_I64, TY_I128, false)
    }

    fn join(&mut self, lo: Slot, hi: Slot) -> Slot {
        let d = self.b.slot(TY_I128);
        self.b.copy(TY_I64, d, lo);
        self.b.copy(TY_I64, d + 8, hi);
        d
    }

    /// `a * b + c + d` for `u128` operands, as `(low, high)` 128-bit halves (64-bit limbs, schoolbook).
    pub fn carrying_mul_add128(&mut self, a: Slot, b: Slot, c: Slot, d: Slot) -> (Slot, Slot) {
        let ty = TY_I128;
        let (a0, a1, b0, b1) = (self.half(a, false), self.half(a, true), self.half(b, false), self.half(b, true));
        let p00 = self.b.bin_new(OP_MUL, ty, a0, b0);
        let p01 = self.b.bin_new(OP_MUL, ty, a0, b1);
        let p10 = self.b.bin_new(OP_MUL, ty, a1, b0);
        let p11 = self.b.bin_new(OP_MUL, ty, a1, b1);
        let add = |s: &mut Self, xs: &[Slot]| -> Slot {
            let mut acc = xs[0];
            for &x in &xs[1..] {
                acc = s.b.bin_new(OP_ADD, ty, acc, x);
            }
            acc
        };
        let (c0, c1, d0, d1) = (self.half(c, false), self.half(c, true), self.half(d, false), self.half(d, true));
        let l00 = self.half(p00, false);
        let s0 = add(self, &[l00, c0, d0]);
        let (h00, l01, l10) = (self.half(p00, true), self.half(p01, false), self.half(p10, false));
        let k0 = self.half(s0, true);
        let s1 = add(self, &[h00, l01, l10, c1, d1, k0]);
        let (h01, h10, l11, k1) =
            (self.half(p01, true), self.half(p10, true), self.half(p11, false), self.half(s1, true));
        let s2 = add(self, &[h01, h10, l11, k1]);
        let (h11, k2) = (self.half(p11, true), self.half(s2, true));
        let s3 = add(self, &[h11, k2]);
        let w = |s: &mut Self, x: Slot| {
            let h = s.tmp(TY_I64);
            s.b.copy(TY_I64, h, x);
            h
        };
        let (r0, r1, r2, r3) = (w(self, s0), w(self, s1), w(self, s2), w(self, s3));
        (self.join(r0, r1), self.join(r2, r3))
    }
}

impl Fx<'_, '_, '_> {
    /// `x as f32/f64` for a 128-bit integer: compiler-rt's `__floattisf` & co in libSystem (round to nearest, ties to
    /// even, as `as` does).
    pub fn wide_to_float(&mut self, x: Slot, signed: bool, f: u8) -> Slot {
        let name = match (signed, f == TY_F32) {
            (true, true) => "___floattisf",
            (true, false) => "___floattidf",
            (false, true) => "___floatuntisf",
            (false, false) => "___floatuntidf",
        };
        let imp = self.b.m.import(name);
        self.b.op(OP_ARG, TY_I128, 0, 0, x, 0);
        self.b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
        let d = self.tmp(f);
        self.b.op(OP_RETVALF, f, 0, d, 0, 0);
        d
    }

    /// `x as i128/u128` for a float: Rust's saturating cast (NaN is 0, out-of-range values the nearest bound), with
    /// `__fixdfti` & co for the values in range (they truncate toward zero).
    pub fn float_to_wide(&mut self, x: Slot, f: u8, signed: bool) -> Slot {
        let d = self.tmp(TY_I128);
        let lim = |v: f64| if f == TY_F32 { (v as f32).to_bits() as u64 } else { v.to_bits() };
        let (hi_bound, lo_bound) =
            if signed { (lim(2f64.powi(127)), lim(-(2f64.powi(127)))) } else { (lim(2f64.powi(128)), lim(-1.0)) };
        let (hb, lb) = (self.konst(f, hi_bound), self.konst(f, lo_bound));
        let (nan, high, low, call, done) =
            (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
        let unord = self.tmp(TY_I8);
        self.b.bin(OP_FCMP_NE, f, unord, x, x);
        self.b.jmp_nz(unord, nan);
        let ge = self.tmp(TY_I8);
        self.b.bin(OP_FCMP_GE, f, ge, x, hb);
        self.b.jmp_nz(ge, high);
        let le = self.tmp(TY_I8);
        self.b.bin(OP_FCMP_LE, f, le, x, lb);
        self.b.jmp_nz(le, low);
        self.goto(call);
        self.b.place(nan);
        let z = self.konst128(0);
        self.b.copy(TY_I128, d, z);
        self.goto(done);
        self.b.place(high);
        let mx = self.konst128(if signed { i128::MAX as u128 } else { u128::MAX });
        self.b.copy(TY_I128, d, mx);
        self.goto(done);
        self.b.place(low);
        let mn = self.konst128(if signed { i128::MIN as u128 } else { 0 });
        self.b.copy(TY_I128, d, mn);
        self.goto(done);
        self.b.place(call);
        let name = match (signed, f == TY_F32) {
            (true, true) => "___fixsfti",
            (true, false) => "___fixdfti",
            (false, true) => "___fixunssfti",
            (false, false) => "___fixunsdfti",
        };
        let imp = self.b.m.import(name);
        self.b.op(OP_ARGF, f, 0, 0, x, 0);
        self.b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
        self.b.op(OP_RETVAL, TY_I128, 0, d, 0, 0);
        self.goto(done);
        self.b.place(done);
        d
    }
}
