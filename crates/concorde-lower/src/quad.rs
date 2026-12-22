//! `f128`: values are their 128 bits (`I128` slots). Arithmetic, comparisons and conversions are calls of
//! compiler_builtins' soft-float functions (`__addtf3`, `__lttf2`, `__extenddftf2`, `__fixtfti`, ...; `%` is libm's
//! `fmodf128`), which every program compiles anyway and which rustc's LLVM calls for `fp128` too; negation flips the
//! sign bit. Literals are converted from their decimal text exactly (`float_bits`, also used for `f16`).

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use concorde_check::ast::k;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_ty::consts::{tk, ty};

const F128: u32 = ty::FLOAT0 + 3;

impl Fx<'_, '_, '_> {
    pub fn is_f128(&mut self, t: u32) -> bool {
        self.cx.tkind(t) == tk::FLOAT && self.cx.ent(t)[1] == 3
    }

    /// A call of compiler_builtins' `name` (in `float::<module>` or libm's `<module>`) with `args`; its result.
    fn soft(&mut self, name: &str, args: Vec<(V, u32)>) -> R<(V, u32)> {
        let module = match name {
            "__addtf3" => "float::add",
            "__subtf3" => "float::sub",
            "__multf3" => "float::mul",
            "__divtf3" => "float::div",
            "fmodf128" => "math::libm_math::fmod",
            "sqrtf128" => "math::libm_math::sqrt",
            "floorf128" => "math::libm_math::floor",
            "ceilf128" => "math::libm_math::ceil",
            "truncf128" => "math::libm_math::trunc",
            "roundf128" => "math::libm_math::round",
            "roundevenf128" => "math::libm_math::roundeven",
            "fmaf128" => "math::libm_math::fma",
            "__powitf2" => "float::pow",
            n if n.starts_with("__fix") || n.starts_with("__float") => "float::conv",
            n if n.starts_with("__extend") => "float::extend",
            n if n.starts_with("__trunc") => "float::trunc",
            _ => "float::cmp",
        };
        let path = format!("compiler_builtins::{module}::{name}");
        let def = self.cx.f.def(&path).ok_or_else(|| format!("`{path}` not found (f128 arithmetic)"))?;
        let sig = self.cx.w.ty_of[def as usize];
        let hl = self.cx.ent(sig)[1];
        let l = self.cx.list(hl);
        let ret = l[l.len() - 1];
        Ok((self.call_def(def, vec![], args, ret)?, ret))
    }

    /// The `f128` float intrinsics (both `1.99` `sqrtf128`..`powif128` and `1.101+` generic `sqrt<f128>`..`powi<f128>`
    /// forms) as libm's and compiler_builtins' functions.
    pub fn intrinsic_f128(&mut self, name: &str, vals: &[(V, u32)]) -> R<Option<V>> {
        let f = match name {
            "sqrtf128" | "floorf128" | "ceilf128" | "truncf128" | "roundf128" | "fmaf128" => name,
            "round_ties_even_f128" => "roundevenf128",
            "powif128" => "__powitf2",
            _ if vals.first().is_some_and(|&(_, t)| self.is_f128(t)) => match name {
                "sqrt" => "sqrtf128",
                "floor" => "floorf128",
                "ceil" => "ceilf128",
                "trunc" => "truncf128",
                "round" => "roundf128",
                "fma" | "fmuladd" => "fmaf128",
                "round_ties_even" => "roundevenf128",
                "powi" => "__powitf2",
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };
        Ok(Some(self.soft(f, vals.to_vec())?.0))
    }

    pub fn arith_f128(&mut self, op: u32, l: Slot, r: Slot) -> R<V> {
        let name = match op {
            k::B_ADD => "__addtf3",
            k::B_SUB => "__subtf3",
            k::B_MUL => "__multf3",
            k::B_DIV => "__divtf3",
            k::B_REM => "fmodf128",
            _ => return Err(format!("f128 operator {op}")),
        };
        Ok(self.soft(name, vec![(V::Sc(l, TY_I128), F128), (V::Sc(r, TY_I128), F128)])?.0)
    }

    /// `l op r`: `__eqtf2(l, r) == 0`, `__lttf2 < 0`, `__letf2 <= 0`, `__gttf2 > 0`, `__getf2 >= 0` (each is false for
    /// NaN operands), `!=` as `!(==)`.
    pub fn compare_f128(&mut self, op: u32, l: Slot, r: Slot) -> R<V> {
        let (name, code) = match op {
            k::B_EQ | k::B_NE => ("__eqtf2", OP_ICMP_EQ),
            k::B_LT => ("__lttf2", OP_ICMP_SLT),
            k::B_LE => ("__letf2", OP_ICMP_SLE),
            k::B_GT => ("__gttf2", OP_ICMP_SLT),
            _ => ("__getf2", OP_ICMP_SLE),
        };
        let (v, rt) = self.soft(name, vec![(V::Sc(l, TY_I128), F128), (V::Sc(r, TY_I128), F128)])?;
        let (ity, _) = self.cx.tint(rt).ok_or("f128 comparison result")?;
        let c = self.sc(v, ity)?;
        let z = self.konst(ity, 0);
        let d = self.tmp(TY_I8);
        // `>` and `>=` compare the other way round: `0 < c`, `0 <= c`.
        if matches!(op, k::B_GT | k::B_GE) {
            self.b.bin(code, ity, d, z, c);
        } else {
            self.b.bin(code, ity, d, c, z);
        }
        if op == k::B_NE {
            let one = self.konst(TY_I8, 1);
            self.b.bin(OP_XOR, TY_I8, d, d, one);
        }
        Ok(V::Sc(d, TY_I8))
    }

    pub fn neg_f128(&mut self, v: V) -> R<V> {
        let a = self.sc(v, TY_I128)?;
        let d = self.b.slot(TY_I128);
        self.b.copy(TY_I128, d, a);
        let m = self.konst(TY_I64, 1 << 63);
        let hi = self.tmp(TY_I64);
        self.b.copy(TY_I64, hi, a + 8);
        self.b.bin(OP_XOR, TY_I64, d + 8, hi, m);
        Ok(V::Sc(d, TY_I128))
    }

    /// `v as tt` where the source or the target is `f128`.
    pub fn cast_f128(&mut self, v: V, st: u32, tt: u32) -> R<V> {
        if self.is_f128(st) && self.is_f128(tt) {
            return Ok(v);
        }
        let from = self.is_f128(st);
        let other = if from { tt } else { st };
        let name = if self.is_f16(other) {
            if from { "__trunctfhf2" } else { "__extendhftf2" }.to_string()
        } else if let Some(f) = self.cx.tfloat(other) {
            let s = if f == TY_F32 { "sf" } else { "df" };
            if from { format!("__trunctf{s}2") } else { format!("__extend{s}tf2") }
        } else {
            let (ity, signed) =
                self.cx.tint(other).ok_or_else(|| format!("cast between f128 and {}", self.cx.show(other)))?;
            // Through 32, 64 or 128 bits: the conversions saturate (and give 0 for NaN), as `as` does, and a narrow
            // integer saturates again at its own bounds (`num_cast` from the 32-bit result).
            let (w, wt) = match ity {
                TY_I128 => ("ti", if signed { ty::INT0 + 4 } else { ty::UINT0 + 4 }),
                TY_I64 | TY_PTR => ("di", if signed { ty::INT0 + 3 } else { ty::UINT0 + 3 }),
                _ => ("si", if signed { ty::INT0 + 2 } else { ty::UINT0 + 2 }),
            };
            let u = if signed { "" } else { "uns" };
            if from {
                let (r, _) = self.soft(&format!("__fix{u}tf{w}"), vec![(v, F128)])?;
                if wt == tt {
                    return Ok(r);
                }
                if matches!(ity, TY_I8 | TY_I16) {
                    let s = self.sc(r, TY_I32)?;
                    let d = self.tmp(TY_I32);
                    self.b.copy(TY_I32, d, s);
                    return Ok(V::Sc(self.saturate_int_narrow(d, TY_I32, ity, signed), ity));
                }
                return self.num_cast(r, wt, tt);
            }
            let wide = if wt == st { v } else { self.num_cast(v, st, wt)? };
            let u = if signed { "" } else { "un" };
            return Ok(self.soft(&format!("__float{u}{w}tf"), vec![(wide, wt)])?.0);
        };
        Ok(self.soft(&name, vec![(v, st)])?.0)
    }
}

/// A tiny unsigned big integer (32-bit limbs, little-endian) for `float_bits`.
#[derive(Clone, PartialEq, Eq)]
struct Big(Vec<u32>);

impl Big {
    fn from_u64(v: u64) -> Big {
        let mut b = Big(vec![v as u32, (v >> 32) as u32]);
        b.trim();
        b
    }
    fn trim(&mut self) { while self.0.last() == Some(&0) { self.0.pop(); } }
    fn bits(&self) -> u32 { self.0.last().map_or(0, |&w| 32 * (self.0.len() as u32 - 1) + 32 - w.leading_zeros()) }
    fn is_zero(&self) -> bool { self.0.is_empty() }
    fn cmp(&self, o: &Big) -> std::cmp::Ordering {
        self.0.len().cmp(&o.0.len()).then_with(|| self.0.iter().rev().cmp(o.0.iter().rev()))
    }
    fn mul_add_small(&mut self, m: u32, a: u32) {
        let mut carry = a as u64;
        for w in &mut self.0 {
            let x = *w as u64 * m as u64 + carry;
            (*w, carry) = (x as u32, x >> 32);
        }
        if carry != 0 { self.0.push(carry as u32); }
    }
    fn shl(&self, n: u32) -> Big {
        let (words, bits) = ((n / 32) as usize, n % 32);
        let mut v = vec![0u32; words];
        let mut carry = 0u32;
        for &w in &self.0 {
            v.push(if bits == 0 { w } else { (w << bits) | carry });
            carry = if bits == 0 { 0 } else { w >> (32 - bits) };
        }
        v.push(carry);
        let mut b = Big(v);
        b.trim();
        b
    }
    fn sub(&mut self, o: &Big) {
        let mut borrow = 0i64;
        for i in 0..self.0.len() {
            let x = self.0[i] as i64 - borrow - *o.0.get(i).unwrap_or(&0) as i64;
            borrow = (x < 0) as i64;
            self.0[i] = x.rem_euclid(1 << 32) as u32;
        }
        self.trim();
    }
}

/// `round(num / den)` to an integer of at most 115 bits, ties to even.
fn div_round(num: &Big, den: &Big) -> u128 {
    let (mut rem, mut q) = (num.clone(), 0u128);
    for i in (0..=116u32).rev() {
        let d = den.shl(i);
        if rem.cmp(&d) != std::cmp::Ordering::Less {
            rem.sub(&d);
            q |= 1 << i;
        }
    }
    match rem.shl(1).cmp(den) {
        std::cmp::Ordering::Greater => q + 1,
        std::cmp::Ordering::Equal if q & 1 == 1 => q + 1,
        _ => q,
    }
}

/// IEEE binary bits of decimal float literal `text` (`mant` mantissa bits, `exp` exponent bits, round-to-nearest-even).
pub fn float_bits(text: &str, mant: u32, exp: u32) -> Option<u128> {
    let t: String = text.chars().filter(|&c| c != '_').collect();
    let t = t.trim_end_matches("f128").trim_end_matches("f16").trim_end_matches("f32").trim_end_matches("f64");
    let (body, e10) = match t.find(['e', 'E']) {
        Some(i) => (&t[..i], t[i + 1..].parse::<i64>().ok()?),
        None => (t, 0),
    };
    let (int, frac) = body.split_once('.').unwrap_or((body, ""));
    let mut num = Big::from_u64(0);
    for c in int.chars().chain(frac.chars()) {
        num.mul_add_small(10, c.to_digit(10)?);
    }
    let e10 = e10 - frac.len() as i64;
    if num.is_zero() { return Some(0); }
    let mut den = Big::from_u64(1);
    let target = if e10 >= 0 { &mut num } else { &mut den };
    for _ in 0..e10.abs() { target.mul_add_small(10, 0); }
    let bias = (1i64 << (exp - 1)) - 1;
    let mut k = num.bits() as i64 - den.bits() as i64;
    let ge = if k >= 0 { num.cmp(&den.shl(k as u32)) } else { num.shl((-k) as u32).cmp(&den) };
    if ge == std::cmp::Ordering::Less { k -= 1; }
    let mut kk = k.max(1 - bias);
    let s = mant as i64 - kk;
    let mut m = if s >= 0 { div_round(&num.shl(s as u32), &den) } else { div_round(&num, &den.shl((-s) as u32)) };
    if m >> (mant + 1) != 0 {
        m >>= 1;
        kk += 1;
    }
    if kk > bias { return Some(((1u128 << exp) - 1) << mant); }
    if m >> mant == 0 { return Some(m); }
    Some((((kk + bias) as u128) << mant) | (m & ((1u128 << mant) - 1)))
}

#[cfg(test)]
mod tests {
    use super::float_bits;

    #[test]
    fn literals() {
        for (s, b) in
            [("1.0", 1.0f64), ("0.1", 0.1), ("123.456e7", 123.456e7), ("2.5e-308", 2.5e-308), ("4.9e-324", 4.9e-324)]
        {
            assert_eq!(float_bits(s, 52, 11), Some(b.to_bits() as u128), "{s}");
        }
        assert_eq!(float_bits("1.0", 112, 15), Some(0x3FFF_u128 << 112));
        assert_eq!(float_bits("0.1f16", 10, 5), Some(0x2E66));
        assert_eq!(float_bits("65520.0", 10, 5), Some(0x7C00));
        // pi to 36 digits: 0x4000921FB54442D18469898CC51701B8 is binary128's pi.
        assert_eq!(
            float_bits("3.14159265358979323846264338327950288", 112, 15),
            Some(0x4000_921F_B544_42D1_8469_898C_C517_01B8)
        );
    }
}
