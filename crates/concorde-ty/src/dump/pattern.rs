//! Pattern types (`pattern_type!(u32 is 1..)`). The splice keeps the `TY_MACRO` node of an expanded one with the base
//! type as its first child, and the type stage lowers it as the base type. What the base type does not say is the
//! valid range, which layout needs for niches: it is read here from the call's tokens after `is`.
//!
//! Patterns: `!null`, ranges `a..b`, `a..=b`, `a..`, `..b`, `..=b`, and or-patterns of ranges that join into one
//! wrapping range (`..0 | 1..` on `i32` is everything but 0). Bounds: integer and char literals, `-` before them,
//! `prim::MAX` / `prim::MIN`, and a const item of the enclosing module named by one identifier (`HALF_USIZE`), whose
//! initializer is evaluated the same way with `+ - * / % << >> & | ^` and parentheses.

use super::Dump;
use crate::consts::tk;
use concorde_resolve::consts::{NONE, dk};
use concorde_syntax::ast;

/// A wrapping valid range in the base type's bits: `start..=end`; `end == None` means "all ones of the base's size"
/// (`!null` on a pointer or a generic base).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidRange {
    pub start: u128,
    pub end: Option<u128>,
}

/// The type node of an expanded pattern type (`TY_MACRO` whose first child is a type), else `None`.
pub fn base_node(d: &Dump, node: u32) -> Option<u32> {
    let is_ty = |n: u32| (ast::TY_PATH..=ast::TY_TYPEOF).contains(&d.kind(n));
    (d.kind(node) == ast::TY_MACRO && d.size(node) > 1 && is_ty(node + 1)).then_some(node + 1)
}

/// The valid range of the pattern type at `node` (see `base_node`), its base being the lowered type `base`.
pub fn valid_range(d: &Dump, node: u32, base: u32) -> Result<ValidRange, String> {
    let delim =
        d.children(node).into_iter().rfind(|&c| d.kind(c) == ast::DELIM).ok_or("pattern type without `(..)`")?;
    let ast = &d.c.parsed.ast;
    let (lo, hi) =
        (ast.tok_lo.as_slice()[delim as usize] as usize + 1, ast.tok_hi.as_slice()[delim as usize] as usize - 1);
    let toks: Vec<String> = (lo..hi).map(|t| d.c.parsed.tok_text(t)).collect();
    let is = toks.iter().position(|t| t == "is").ok_or("pattern type without `is`")?;
    let pat = &toks[is + 1..];
    if pat.len() == 2 && pat[0] == "!" && pat[1] == "null" {
        return Ok(ValidRange { start: 1, end: None });
    }
    let e = d.l.interner.view().ty(base);
    let (bits, signed) = match e.kind {
        tk::INT | tk::UINT => ([8, 16, 32, 64, 128, 64][e.a.min(5) as usize], e.kind == tk::INT),
        tk::CHAR => (32, false),
        _ => return Err(format!("range pattern on a base of kind {}", tk::NAMES[e.kind.min(tk::N - 1) as usize])),
    };
    let mask = if bits == 128 { u128::MAX } else { (1u128 << bits) - 1 };
    let (min, max): (i128, i128) = match (e.kind, signed) {
        (tk::CHAR, _) => (0, 0x10_FFFF),
        (_, true) => (-(1i128 << (bits - 1)), (1i128 << (bits - 1)).wrapping_sub(1)),
        (_, false) => (0, if bits == 128 { -1 } else { ((1u128 << bits) - 1) as i128 }),
    };
    let scope = scope_module(d, node);
    let cx = Cx { d, scope };
    let mut joined: Option<(u128, u128)> = None;
    for alt in pat.split(|t| t == "|") {
        let dots = alt.windows(2).position(|w| w[0] == "." && w[1] == ".").ok_or("pattern type: not a range")?;
        let incl = alt.get(dots + 2).is_some_and(|t| t == "=");
        let a = if dots == 0 { min } else { cx.eval(&alt[..dots], 0)? };
        let rest = &alt[dots + if incl { 3 } else { 2 }..];
        let b = match (rest.is_empty(), incl) {
            (true, false) => max,
            (true, true) => return Err("pattern type: `..=` without an end".into()),
            (false, true) => cx.eval(rest, 0)?,
            (false, false) => cx.eval(rest, 0)?.wrapping_sub(1),
        };
        let r = (a as u128 & mask, b as u128 & mask);
        joined = Some(match joined {
            None => r,
            Some(j) if j.1.wrapping_add(1) & mask == r.0 => (j.0, r.1),
            Some(j) if r.1.wrapping_add(1) & mask == j.0 => (r.0, j.1),
            Some(_) => return Err("pattern type: ranges that do not join into one".into()),
        });
    }
    let (start, end) = joined.ok_or("pattern type: empty pattern")?;
    Ok(ValidRange { start, end: Some(end) })
}

/// The module (container index) of the item around `node`.
fn scope_module(d: &Dump, node: u32) -> u32 {
    let parent = d.c.parsed.ast.parent.as_slice();
    let mut n = node;
    for _ in 0..parent.len() {
        if let Some(def) = d.def_of(n) {
            return d.defs[def as usize].module;
        }
        n = parent[n as usize];
        if n == NONE {
            break;
        }
    }
    NONE
}

struct Cx<'a, 'b> {
    d: &'b Dump<'a>,
    scope: u32,
}

/// Binding power of a binary operator.
fn prec(op: &str) -> Option<u8> {
    Some(match op {
        "|" => 1,
        "^" => 2,
        "&" => 3,
        "<<" | ">>" => 4,
        "+" | "-" => 5,
        "*" | "/" | "%" => 6,
        _ => return None,
    })
}

impl Cx<'_, '_> {
    /// The value of the expression `toks` (token texts), `depth` const items deep.
    fn eval(&self, toks: &[String], depth: u32) -> Result<i128, String> {
        // `<<` and `>>` arrive as two tokens.
        let mut t: Vec<&str> = vec![];
        for s in toks {
            match (t.last().copied(), s.as_str()) {
                (Some("<"), "<") => *t.last_mut().unwrap() = "<<",
                (Some(">"), ">") => *t.last_mut().unwrap() = ">>",
                _ => t.push(s),
            }
        }
        let mut i = 0;
        let v = self.expr(&t, &mut i, 0, depth)?;
        if i != t.len() {
            return Err(format!("pattern type: cannot evaluate `{}`", t.join(" ")));
        }
        Ok(v)
    }

    fn expr(&self, t: &[&str], i: &mut usize, min: u8, depth: u32) -> Result<i128, String> {
        let mut lhs = self.unary(t, i, depth)?;
        while let Some(&op) = t.get(*i) {
            let Some(p) = prec(op).filter(|&p| p >= min) else { break };
            *i += 1;
            let rhs = self.expr(t, i, p + 1, depth)?;
            let sh = |r: i128| u32::try_from(r).ok().filter(|&s| s < 128);
            lhs = match op {
                "|" => lhs | rhs,
                "^" => lhs ^ rhs,
                "&" => lhs & rhs,
                "<<" => lhs << sh(rhs).ok_or("pattern type: shift out of range")?,
                // Values of unsigned types up to 64 bits are non-negative here, so this is the logical shift too.
                ">>" => lhs >> sh(rhs).ok_or("pattern type: shift out of range")?,
                "+" => lhs.wrapping_add(rhs),
                "-" => lhs.wrapping_sub(rhs),
                "*" => lhs.wrapping_mul(rhs),
                "/" => lhs.checked_div(rhs).ok_or("pattern type: division by zero")?,
                _ => lhs.checked_rem(rhs).ok_or("pattern type: division by zero")?,
            };
        }
        Ok(lhs)
    }

    fn unary(&self, t: &[&str], i: &mut usize, depth: u32) -> Result<i128, String> {
        let tok = *t.get(*i).ok_or("pattern type: expression ends early")?;
        *i += 1;
        if tok == "-" {
            return Ok(self.unary(t, i, depth)?.wrapping_neg());
        }
        if tok == "(" {
            let v = self.expr(t, i, 0, depth)?;
            if t.get(*i) != Some(&")") {
                return Err("pattern type: unbalanced `(`".into());
            }
            *i += 1;
            return Ok(v);
        }
        if let Some(v) = literal(tok) {
            return Ok(v);
        }
        // `prim::MAX` / `prim::MIN`.
        if t.get(*i) == Some(&":") && t.get(*i + 1) == Some(&":") {
            let which = *t.get(*i + 2).ok_or("pattern type: path ends early")?;
            *i += 3;
            return prim_const(tok, which).ok_or_else(|| format!("pattern type: unknown constant {tok}::{which}"));
        }
        self.const_item(tok, depth)
    }

    /// A const item of the scope module named `name`, evaluated from its initializer.
    fn const_item(&self, name: &str, depth: u32) -> Result<i128, String> {
        if depth >= 4 {
            return Err("pattern type: constants nested too deep".into());
        }
        let d = self.d;
        let found: Vec<_> =
            d.defs.iter().filter(|x| x.kind == dk::CONST && x.module == self.scope && d.sym(x.name) == name).collect();
        let [def] = found.as_slice() else {
            return Err(format!("pattern type: no single const `{name}` in the module"));
        };
        let init =
            d.children(def.node).into_iter().find(|&c| d.kind(c) == ast::CONST_INIT).ok_or("const without a value")?;
        let a = &d.c.parsed.ast;
        let (lo, hi) = (a.tok_lo.as_slice()[init as usize] as usize, a.tok_hi.as_slice()[init as usize] as usize);
        let toks: Vec<String> = (lo..hi).map(|t| d.c.parsed.tok_text(t)).collect();
        self.eval(&toks, depth + 1)
    }
}

/// An integer literal (`_` separators, `0x`/`0o`/`0b`, a type suffix) or a char literal (`'a'`, `'\u{10ffff}'`).
fn literal(s: &str) -> Option<i128> {
    if let Some(body) = s.strip_prefix('\'').and_then(|b| b.strip_suffix('\'')) {
        let c = match body.strip_prefix("\\u{").and_then(|h| h.strip_suffix('}')) {
            Some(hex) => u32::from_str_radix(&hex.replace('_', ""), 16).ok()?,
            None => match body {
                "\\n" => 10,
                "\\r" => 13,
                "\\t" => 9,
                "\\0" => 0,
                "\\\\" => 92,
                "\\'" => 39,
                _ => {
                    let mut it = body.chars();
                    let c = it.next()?;
                    if it.next().is_some() {
                        return None;
                    }
                    c as u32
                }
            },
        };
        return Some(c as i128);
    }
    if !s.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let s = s.replace('_', "");
    let (radix, digits) = match s.get(..2) {
        Some("0x") => (16, &s[2..]),
        Some("0o") => (8, &s[2..]),
        Some("0b") => (2, &s[2..]),
        _ => (10, &s[..]),
    };
    let end = digits.find(|c: char| !c.is_digit(radix)).unwrap_or(digits.len());
    u128::from_str_radix(&digits[..end], radix).ok().map(|v| v as i128)
}

/// `MAX` / `MIN` of a primitive integer or `char`, as the bits of the value (sign-extended for the signed types).
fn prim_const(ty: &str, which: &str) -> Option<i128> {
    let (bits, signed) = match ty {
        "char" => return Some(if which == "MAX" { 0x10_FFFF } else { 0 }),
        "usize" => (64, false),
        "isize" => (64, true),
        _ => (ty.get(1..)?.parse::<u32>().ok()?, ty.starts_with('i')),
    };
    if !matches!(bits, 8 | 16 | 32 | 64 | 128) || !(ty.starts_with('i') || ty.starts_with('u')) {
        return None;
    }
    Some(match (which, signed) {
        ("MAX", false) if bits == 128 => -1,
        ("MAX", false) => ((1u128 << bits) - 1) as i128,
        ("MAX", true) => (1i128 << (bits - 1)).wrapping_sub(1),
        ("MIN", false) => 0,
        ("MIN", true) => (1i128 << (bits - 1)).wrapping_neg(),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_and_prim_consts() {
        assert_eq!(literal("999_999_999"), Some(999_999_999));
        assert_eq!(literal("0x10ffff"), Some(0x10ffff));
        assert_eq!(literal("1u32"), Some(1));
        assert_eq!(literal("'\\u{10ffff}'"), Some(0x10ffff));
        assert_eq!(literal("'\\u{1}'"), Some(1));
        assert_eq!(prim_const("u32", "MAX"), Some(u32::MAX as i128));
        assert_eq!(prim_const("i32", "MIN"), Some(i32::MIN as i128));
        assert_eq!(prim_const("usize", "MAX"), Some(u64::MAX as i128));
        assert_eq!(prim_const("u128", "MAX"), Some(-1));
        assert_eq!(prim_const("f32", "MAX"), None);
    }
}
