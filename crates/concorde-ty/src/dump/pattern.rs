//! Pattern types (`pattern_type!(u32 is 1..)`). The splice keeps the `TY_MACRO` node of an expanded one with the base
//! type as its first child, and the type stage lowers it as the base type. What the base type does not say is the
//! valid range, which layout needs for niches: it is read here from the call's tokens after `is`.
//!
//! Patterns: `!null`, ranges `a..b`, `a..=b`, `a..`, `..b`, `..=b`, and or-patterns of ranges that join into one
//! wrapping range (`..0 | 1..` on `i32` is everything but 0). Bounds: integer and char literals, `-` before them,
//! `prim::MAX` / `prim::MIN`, and a const item of the enclosing module named by one identifier (`HALF_USIZE`), whose
//! initializer is evaluated the same way with `+ - * / % << >> & | ^` and parentheses.

use super::Dump;
use crate::const_expr;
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
    let (min, max) = int_range_bounds(e.kind, bits, signed);
    let scope = scope_module(d, node);
    let eval = |toks: &[String]| eval_bound(d, scope, toks, 0);
    let mut joined: Option<(u128, u128)> = None;
    for alt in pat.split(|t| t == "|") {
        let dots = alt.windows(2).position(|w| w[0] == "." && w[1] == ".").ok_or("pattern type: not a range")?;
        let incl = alt.get(dots + 2).is_some_and(|t| t == "=");
        let a = if dots == 0 { min } else { eval(&alt[..dots])? };
        let rest = &alt[dots + if incl { 3 } else { 2 }..];
        let b = match (rest.is_empty(), incl) {
            (true, false) => max,
            (true, true) => return Err("pattern type: `..=` without an end".into()),
            (false, true) => eval(rest)?,
            (false, false) => eval(rest)?.wrapping_sub(1),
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

fn eval_bound(d: &Dump, scope: u32, toks: &[String], depth: u32) -> Result<i128, String> {
    if depth >= 4 {
        return Err("pattern type: constants nested too deep".into());
    }
    const_expr::eval_wrapping(toks, &|name| {
        let mut found =
            d.defs.iter().filter(|x| x.kind == dk::CONST && x.module == scope && d.sym(x.name) == name);
        let def = found.next()?;
        if found.next().is_some() {
            return None;
        }
        let init = d.children(def.node).into_iter().find(|&c| d.kind(c) == ast::CONST_INIT)?;
        let a = &d.c.parsed.ast;
        let (lo, hi) = (a.tok_lo.as_slice()[init as usize] as usize, a.tok_hi.as_slice()[init as usize] as usize);
        let init_toks: Vec<String> = (lo..hi).map(|t| d.c.parsed.tok_text(t)).collect();
        eval_bound(d, scope, &init_toks, depth + 1).ok()
    })
    .ok_or_else(|| format!("pattern type: cannot evaluate `{}`", toks.join(" ")))
}

/// Full `(min, max)` bounds of a pattern-type base (`char` or `bits`-wide signed/unsigned integer) without
/// debug-mode overflow on `bits == 128` (`i128::MIN`).
fn int_range_bounds(kind: u32, bits: u32, signed: bool) -> (i128, i128) {
    match (kind, signed) {
        (tk::CHAR, _) => (0, 0x10_FFFF),
        (_, true) => (i128::MIN >> (128 - bits), ((1u128 << (bits - 1)) - 1) as i128),
        (_, false) => (0, (u128::MAX >> (128 - bits)) as i128),
    }
}

#[cfg(test)]
mod tests {
    use super::int_range_bounds;
    use crate::const_expr::{literal, prim_const};
    use crate::consts::tk;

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

    #[test]
    fn int_range_bounds_all_widths_including_i128_min() {
        assert_eq!(int_range_bounds(tk::CHAR, 32, false), (0, 0x10_FFFF));
        assert_eq!(int_range_bounds(tk::INT, 8, true), (i8::MIN as i128, i8::MAX as i128));
        assert_eq!(int_range_bounds(tk::INT, 16, true), (i16::MIN as i128, i16::MAX as i128));
        assert_eq!(int_range_bounds(tk::INT, 32, true), (i32::MIN as i128, i32::MAX as i128));
        assert_eq!(int_range_bounds(tk::INT, 64, true), (i64::MIN as i128, i64::MAX as i128));
        assert_eq!(int_range_bounds(tk::INT, 128, true), (i128::MIN, i128::MAX));
        assert_eq!(int_range_bounds(tk::UINT, 8, false), (0, u8::MAX as i128));
        assert_eq!(int_range_bounds(tk::UINT, 16, false), (0, u16::MAX as i128));
        assert_eq!(int_range_bounds(tk::UINT, 32, false), (0, u32::MAX as i128));
        assert_eq!(int_range_bounds(tk::UINT, 64, false), (0, u64::MAX as i128));
        assert_eq!(int_range_bounds(tk::UINT, 128, false), (0, u128::MAX as i128));
    }
}
