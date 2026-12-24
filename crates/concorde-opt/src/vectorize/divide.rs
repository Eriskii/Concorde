//! Division and remainder by constants, in lanes: a multiplication and a shift.
//!
//! `x / d` is `x * m >> s` with `m = 2^s / d` rounded up, if the error is too small to reach the next number: with
//! `e = m * d - 2^s`, for every `x` with `x * e < 2^s`. How large `x` can be often is known, and makes `m` smaller.

use super::expr::{Conv, Graph, Id, Node, lane_mask};
use crate::ir::{VecBinOp as B, VecElem, VecUnOp as U};

/// The smallest shift from `least` on, and its multiplier (above `2^s / d`, even where that is exact, if `strict`), for
/// numbers up to `max`.
fn magic(max: u64, d: u64, least: u32, strict: bool) -> (u128, u32) {
    let (max, d) = (max as u128, d as u128);
    (least..)
        .find_map(|s| {
            let one = 1u128 << s;
            let m = if strict { one / d + 1 } else { one.div_ceil(d) };
            (max * (m * d - one) < one).then_some((m, s))
        })
        .expect("a shift by the bits of both is enough")
}

fn half(e: VecElem) -> Option<VecElem> {
    match e {
        VecElem::I64 => Some(VecElem::I32),
        VecElem::I32 => Some(VecElem::I16),
        VecElem::I16 => Some(VecElem::I8),
        _ => None,
    }
}

impl Graph {
    /// `a / d` for a constant `d` that is not 0, rounded toward zero. `None` if it takes operations no target has.
    pub fn divide(&mut self, elem: VecElem, a: Id, d: u64, signed: bool) -> Option<Id> {
        let bits = elem.bits();
        let d = d & lane_mask(elem);
        if signed && (self.umax(a) > lane_mask(elem) >> 1 || d > lane_mask(elem) >> 1) {
            return self.divide_signed(elem, a, ((d << (64 - bits)) as i64) >> (64 - bits));
        }
        let max = self.umax(a);
        if d == 0 {
            return None;
        }
        if d > max {
            return Some(self.konst(elem, 0));
        }
        if d.is_power_of_two() {
            return Some(self.shift(elem, U::UShrImm(d.trailing_zeros() as u8), a));
        }
        // In lanes of half the width, if that is where the numbers come from.
        if let Some(h) = half(elem)
            && max <= lane_mask(h)
            && let Some(x) = self.low(a, h, 8)
        {
            let q = self.divide(h, x, d, false)?;
            return Some(self.conv(h, elem, Conv::ZExt, q));
        }
        // (Lanes of 64 bits have no product twice as wide.)
        elem.widen()?;
        let (m, s) = magic(max, d, 0, false);
        if m * max as u128 <= lane_mask(elem) as u128 {
            let m = self.konst(elem, m as u64);
            let p = self.bin(elem, B::Mul, a, m);
            return Some(self.shift(elem, U::UShrImm(s as u8), p));
        }
        if m <= lane_mask(elem) as u128 {
            let p = self.product(elem, a, m as u64, Conv::ZExt)?;
            return Some(self.high(elem, p, s, U::UShrImm));
        }
        // One bit too many. An even divisor has a bit to give.
        if d.is_multiple_of(2) {
            let z = d.trailing_zeros();
            let x = self.shift(elem, U::UShrImm(z as u8), a);
            return self.divide(elem, x, d >> z, false);
        }
        // `(x * 2^bits + x * low) >> s`, and `x + high` halved without overflow.
        let p = self.product(elem, a, m as u64 & lane_mask(elem), Conv::ZExt)?;
        let hi = self.high(elem, p, bits, U::UShrImm);
        let rest = self.bin(elem, B::Sub, a, hi);
        let rest = self.shift(elem, U::UShrImm(1), rest);
        let sum = self.bin(elem, B::Add, rest, hi);
        Some(self.shift(elem, U::UShrImm((s - bits - 1) as u8), sum))
    }

    fn divide_signed(&mut self, elem: VecElem, a: Id, d: i64) -> Option<Id> {
        let bits = elem.bits();
        let by = d.unsigned_abs();
        if by < 2 || by > lane_mask(elem) >> 1 {
            // (By the smallest number: 1 for that number only.)
            return match d {
                1 => Some(a),
                -1 => Some(self.un(elem, U::Neg, a)),
                _ => None,
            };
        }
        // An extended number: its quotient, extended.
        if let Node::Conv { from, op: op @ (Conv::ZExt | Conv::SExt), a: x, .. } = self.at(a)
            && by <= lane_mask(from) >> 1
        {
            let q = match op {
                Conv::SExt => self.divide_signed(from, x, d)?,
                _ => self.divide(from, x, by, false)?,
            };
            let q = self.conv(from, elem, op, q);
            return Some(if op == Conv::ZExt && d < 0 { self.un(elem, U::Neg, q) } else { q });
        }
        let negative = self.shift(elem, U::UShrImm(bits as u8 - 1), a);
        let q = if by.is_power_of_two() {
            // Rounded toward zero: a negative number first gets `by - 1` more.
            let k = by.trailing_zeros();
            let sign = self.shift(elem, U::SShrImm(bits as u8 - 1), a);
            let more = self.shift(elem, U::UShrImm((bits - k) as u8), sign);
            let x = self.bin(elem, B::Add, a, more);
            self.shift(elem, U::SShrImm(k as u8), x)
        } else {
            elem.widen()?;
            let (m, s) = magic(1 << (bits - 1), by, bits, true);
            let (m, low) = (m as u64, lane_mask(elem) >> 1);
            let q = if m <= low || bits < 32 {
                let p = self.product(elem, a, m, Conv::SExt)?;
                self.high(elem, p, s, U::SShrImm)
            } else {
                // The multiplier as a negative number, and what that takes away.
                let p = self.product(elem, a, m | !lane_mask(elem), Conv::SExt)?;
                let hi = self.high(elem, p, bits, U::SShrImm);
                let hi = self.bin(elem, B::Add, hi, a);
                self.shift(elem, U::SShrImm((s - bits) as u8), hi)
            };
            self.bin(elem, B::Add, q, negative)
        };
        Some(if d < 0 { self.un(elem, U::Neg, q) } else { q })
    }

    /// `a % d`, with the sign of `a`.
    pub fn remainder(&mut self, elem: VecElem, a: Id, d: u64, signed: bool) -> Option<Id> {
        let d = d & lane_mask(elem);
        if d.is_power_of_two() && (!signed || self.umax(a) <= lane_mask(elem) >> 1) {
            let low = self.konst(elem, d - 1);
            return Some(self.bin(elem, B::And, a, low));
        }
        let q = self.divide(elem, a, d, signed)?;
        let d = self.konst(elem, d);
        let p = self.bin(elem, B::Mul, q, d);
        Some(self.bin(elem, B::Sub, a, p))
    }

    /// `a * m` in lanes of twice the width.
    fn product(&mut self, elem: VecElem, a: Id, m: u64, ext: Conv) -> Option<Id> {
        let wide = elem.widen()?;
        let (a, m) = (self.conv(elem, wide, ext, a), self.konst(wide, m));
        // (Not `bin`, which would see through the extension and do it narrow or take it apart.)
        Some(self.add(Node::Bin { elem: wide, op: B::Mul, a: a.min(m), b: a.max(m) }))
    }

    /// The low half of `p >> s`.
    fn high(&mut self, elem: VecElem, p: Id, s: u32, shift: fn(u8) -> U) -> Id {
        let wide = elem.widen().expect("a product");
        let bits = elem.bits();
        if s < bits {
            let x = self.shift(wide, shift(s as u8), p);
            return self.conv(wide, elem, Conv::Trunc, x);
        }
        // The upper half as it is, then the rest of the way.
        let x = self.add(Node::Un { elem: wide, op: U::UShrImm(bits as u8), a: p });
        let x = self.add(Node::Conv { from: wide, to: elem, op: Conv::Trunc, a: x });
        self.shift(elem, shift((s - bits) as u8), x)
    }

    fn shift(&mut self, elem: VecElem, op: U, a: Id) -> Id {
        if let U::UShrImm(0) | U::SShrImm(0) = op { a } else { self.un(elem, op, a) }
    }
}

#[cfg(test)]
mod tests {
    use super::super::expr::tests::{Eval, leaf};
    use super::*;

    fn check(elem: VecElem, d: u64, xs: &[u64], max: Option<u64>) -> u32 {
        let mask = lane_mask(elem);
        let signed = |x: u64| ((x << (64 - elem.bits())) as i64) >> (64 - elem.bits());
        let mut done = 0;
        for sign in [false, true] {
            let mut g = Graph::new();
            let mut x = leaf(&mut g, elem, 0);
            if let Some(max) = max {
                let k = g.konst(elem, max);
                x = g.bin(elem, B::MinU, x, k);
            }
            let (q, r) = (g.divide(elem, x, d, sign), g.remainder(elem, x, d, sign));
            assert_eq!(q.is_some(), r.is_some() && !(d.is_power_of_two() && q.is_none()), "{elem:?} / {d}");
            let (Some(q), Some(r)) = (q, r) else { continue };
            done += 1;
            for &x in xs {
                let ev = Eval { g: &g, ins: [x, 0, 0] };
                let x = (x & mask).min(max.unwrap_or(mask));
                let want = if sign {
                    let (x, d) = (signed(x), signed(d));
                    (x.wrapping_div(d) as u64 & mask, x.wrapping_rem(d) as u64 & mask)
                } else {
                    (x / d, x % d)
                };
                assert_eq!((ev.val(q), ev.val(r)), want, "{x} / {d}, {elem:?}, signed: {sign}, max: {max:?}");
                assert!(ev.val(q) <= g.umax(q) && ev.val(r) <= g.umax(r));
            }
        }
        done
    }

    #[test]
    fn bytes_by_everything() {
        let xs: Vec<u64> = (0..256).collect();
        for d in 1..256 {
            for max in [None, Some(9), Some(99), Some(127), Some(200)] {
                assert!(check(VecElem::I8, d, &xs, max) >= 1, "{d}");
            }
        }
    }

    #[test]
    fn words_by_many() {
        let all: Vec<u64> = (0..1 << 16).collect();
        for d in (1..=20).chain([100, 255, 256, 257, 641, 1000, 10_000, 32_767, 32_769, 65_534, 65_535, 65_529]) {
            assert!(check(VecElem::I16, d, &all, None) >= 1);
            check(VecElem::I16, d, &all, Some(65_152));
        }
        let mut r = 0x2545_F491_4F6C_DD1Du64;
        for i in 0..4000u64 {
            r = r.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            let d = if i < 200 { i + 1 } else { (r >> 20 & 0xFFFF_FFFF) >> (r >> 58 & 31) }.max(1);
            // Around multiples of the divisor, and the ends.
            let mut xs = vec![0, 1, 0x7FFF_FFFF, 0x8000_0000, 0x8000_0001, 0xFFFF_FFFF, 0xFFFF_FFFE];
            for k in [1, 2, 3, r >> 40, r >> 33, 0xFFFF_FFFF / d, 0x7FFF_FFFF / d, 0x8000_0000 / d] {
                xs.extend([-1i64, 0, 1].map(|o| k.wrapping_mul(d).wrapping_add(o as u64) & 0xFFFF_FFFF));
                xs.extend(
                    [-1i64, 0, 1].map(|o| (k.wrapping_mul(d).wrapping_add(o as u64)).wrapping_neg() & 0xFFFF_FFFF),
                );
            }
            check(VecElem::I32, d, &xs, None);
            check(VecElem::I32, d, &xs, Some(r >> 35));
        }
    }

    #[test]
    fn numbers_known_to_be_small_need_less() {
        // Two products of bytes and a rounding term, by 255: one widening multiplication and a shift each half.
        let mut g = Graph::new();
        let (a, b) = (leaf(&mut g, VecElem::I8, 0), leaf(&mut g, VecElem::I8, 1));
        let (a, b) = (g.resize(a, VecElem::I16, false), g.resize(b, VecElem::I16, false));
        let p = g.bin(VecElem::I16, B::Mul, a, b);
        let k = g.konst(VecElem::I16, 127);
        let p = g.bin(VecElem::I16, B::Add, p, k);
        let q = g.divide(VecElem::I16, p, 255, false).unwrap();
        for (x, y) in [(255, 255), (254, 1), (255, 1), (0, 9), (17, 15), (16, 15)] {
            assert_eq!(Eval { g: &g, ins: [x, y, 0] }.val(q), (x * y + 127) / 255);
        }
        // A byte that was extended twice is divided as one.
        let c = leaf(&mut g, VecElem::I8, 2);
        let w = g.resize(c, VecElem::I32, false);
        let q = g.divide(VecElem::I32, w, 10, false).unwrap();
        assert!(matches!(g.at(q), Node::Conv { from: VecElem::I16, op: Conv::ZExt, .. }));
        assert_eq!(g.umax(q), 25);
    }
}
