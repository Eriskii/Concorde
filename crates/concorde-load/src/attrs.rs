//! Reading attributes from tokens: the content of `#[..]`, `cfg_attr` expansion into its attributes, and the
//! `path = "..."` value of a `mod` declaration.
//!
//! Everything works on token ranges, so the same code serves the arena's `ATTR` leaves (whose token range is the
//! whole `#[..]`) and attributes found by a token walk inside macro invocations (`cfg_if!`, `cfg_select!`).

use crate::cfgeval::{self, CfgError};
use crate::cfgset::CfgSet;
use crate::toks::Toks;
use concorde_lex::TokenKind;

/// Token range `[lo, hi)` of an attribute's content: the path and arguments between `[` and `]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attr {
    pub lo: usize,
    pub hi: usize,
}

impl Attr {
    /// The first path segment (`cfg`, `path`, `unsafe`, `rustfmt`, ...), when the content starts with an identifier.
    pub fn name<'a>(&self, t: &Toks<'a>) -> &'a [u8] {
        if self.lo < self.hi && t.is(self.lo, TokenKind::Ident) { t.text(self.lo) } else { b"" }
    }

    /// `name(args)`: the token range inside the parentheses (or any delimiter) right after the name.
    pub fn delimited_args(&self, t: &Toks) -> Option<(usize, usize)> {
        (self.lo + 1 < self.hi && t.is_open(self.lo + 1) && t.close(self.lo + 1) < self.hi)
            .then(|| (self.lo + 2, t.close(self.lo + 1)))
    }

    /// `name = "value"`: the string value.
    pub fn str_value<'a>(&self, t: &Toks<'a>) -> Option<&'a [u8]> {
        (self.lo + 2 < self.hi && t.is_punct(self.lo + 1, b'=')).then(|| t.str_value(self.lo + 2)).flatten()
    }

    /// Whether this attribute is `test` / `bench`, bare or via `(::)?(core|std)::prelude::(v1|rust_*)::{test,bench}`.
    pub fn is_test_or_bench(&self, t: &Toks) -> bool {
        if self.lo + 1 == self.hi {
            return t.is(self.lo, TokenKind::Ident) && matches!(t.text(self.lo), b"test" | b"bench");
        }
        let mut i = self.lo;
        if i + 2 <= self.hi && t.is_path_sep(i) {
            i += 2;
        }
        i + 10 == self.hi
            && t.is(i, TokenKind::Ident)
            && matches!(t.text(i), b"core" | b"std")
            && t.is_path_sep(i + 1)
            && t.is_ident(i + 3, b"prelude")
            && t.is_path_sep(i + 4)
            && t.is(i + 6, TokenKind::Ident)
            && matches!(t.text(i + 6), b"v1" | b"rust_2015" | b"rust_2018" | b"rust_2021" | b"rust_2024")
            && t.is_path_sep(i + 7)
            && t.is(i + 9, TokenKind::Ident)
            && matches!(t.text(i + 9), b"test" | b"bench")
    }
}

/// The content range of the attribute spanning tokens `lo..hi` (`# [ .. ]` or `# ! [ .. ]`).
pub fn content(t: &Toks, lo: usize, hi: usize) -> Option<Attr> {
    let mut i = lo;
    if !t.is_punct(i, b'#') {
        return None;
    }
    i += 1;
    if t.is_punct(i, b'!') {
        i += 1;
    }
    (t.is(i, TokenKind::OpenBracket) && hi >= i + 2).then(|| Attr { lo: i + 1, hi: hi - 1 })
}

/// Splits tokens `lo..hi` at commas that are not inside a delimiter group, calling `f(chunk_lo, chunk_hi)` for
/// every non-empty chunk.
pub fn split_commas(t: &Toks, lo: usize, hi: usize, mut f: impl FnMut(usize, usize)) {
    let (mut start, mut j) = (lo, lo);
    while j < hi {
        if t.is_open(j) {
            j = t.close(j) + 1;
        } else if t.is_punct(j, b',') {
            if j > start {
                f(start, j);
            }
            start = j + 1;
            j += 1;
        } else {
            j += 1;
        }
    }
    if hi > start {
        f(start, hi);
    }
}

/// Calls `f` with every effective attribute of `a`: `a` itself, or, for `cfg_attr(pred, a1, a2, ..)` whose
/// predicate holds, each `ai` (recursively); a `cfg_attr` whose predicate is false yields nothing.
pub fn effective(t: &Toks, set: &CfgSet, a: Attr, f: &mut dyn FnMut(Attr)) -> Result<(), CfgError> {
    if a.name(t) != b"cfg_attr" {
        f(a);
        return Ok(());
    }
    let Some((lo, hi)) = a.delimited_args(t) else { return Ok(()) };
    let mut err = Ok(());
    let mut idx = 0;
    let mut holds = false;
    split_commas(t, lo, hi, |cl, ch| {
        if idx == 0 {
            match cfgeval::eval(t, set, cl, ch) {
                Ok(v) => holds = v,
                Err(e) => err = Err(e),
            }
        } else if holds && let Err(e) = effective(t, set, Attr { lo: cl, hi: ch }, f) {
            err = Err(e);
        }
        idx += 1;
    });
    err
}

/// Whether the cfg-like attributes among `a`'s effective attributes keep the item: every `cfg(pred)` must hold.
pub fn cfg_holds(t: &Toks, set: &CfgSet, a: Attr) -> Result<bool, CfgError> {
    let mut keep = true;
    let mut err = Ok(());
    effective(t, set, a, &mut |e| {
        if e.name(t) == b"cfg" {
            match e.delimited_args(t) {
                Some((lo, hi)) => match cfgeval::eval(t, set, lo, hi) {
                    Ok(v) => keep &= v,
                    Err(x) => err = Err(x),
                },
                None => err = Err(CfgError::ExpectedPredicate(e.lo as u32)),
            }
        }
    })?;
    err.map(|_| keep)
}

/// The `#[path = ".."]` value among `a`'s effective attributes.
pub fn path_value<'a>(t: &Toks<'a>, set: &CfgSet, a: Attr) -> Result<Option<&'a [u8]>, CfgError> {
    let mut found = None;
    effective(t, set, a, &mut |e| {
        if e.name(t) == b"path" {
            found = e.str_value(t).or(found);
        }
    })?;
    Ok(found)
}

/// Whether a `cfg_attr(pred, ..)` attribute's predicate holds (the attribute is then replaced by its attributes).
pub fn cfg_attr_holds(t: &Toks, set: &CfgSet, a: Attr) -> Result<bool, CfgError> {
    let Some((lo, hi)) = a.delimited_args(t) else { return Ok(false) };
    let mut res = Ok(false);
    let mut first = true;
    split_commas(t, lo, hi, |cl, ch| {
        if first {
            res = cfgeval::eval(t, set, cl, ch);
            first = false;
        }
    });
    res
}

/// Evaluates a `cfg_attr(pred, a1, a2, ..)` attribute in one pass, returning:
/// - `keep`: whether all effective `cfg(..)` sub-attributes hold (or `Err` on a malformed predicate),
/// - `expands`: whether `pred` held (`mark::EXPAND` vs `mark::INERT`),
/// - `is_test`: when `check_test` is true and `pred` held, whether any effective sub-attribute is `test`/`bench`.
pub fn eval_cfg_attr_once(t: &Toks, set: &CfgSet, a: Attr, check_test: bool) -> (Result<bool, CfgError>, bool, bool) {
    let Some((lo, hi)) = a.delimited_args(t) else {
        return (Ok(true), false, false);
    };
    let mut err = Ok(());
    let mut keep = true;
    let mut expands = false;
    let mut is_test = false;
    let mut idx = 0usize;
    split_commas(t, lo, hi, |cl, ch| {
        if idx == 0 {
            match cfgeval::eval(t, set, cl, ch) {
                Ok(v) => expands = v,
                Err(e) => err = Err(e),
            }
        } else if expands {
            let r = effective(t, set, Attr { lo: cl, hi: ch }, &mut |e| {
                if e.name(t) == b"cfg" {
                    match e.delimited_args(t) {
                        Some((alo, ahi)) => match cfgeval::eval(t, set, alo, ahi) {
                            Ok(v) => keep &= v,
                            Err(x) => err = Err(x),
                        },
                        None => err = Err(CfgError::ExpectedPredicate(e.lo as u32)),
                    }
                } else if check_test && !is_test && e.is_test_or_bench(t) {
                    is_test = true;
                }
            });
            if let Err(e) = r {
                err = Err(e);
            }
        }
        idx += 1;
    });
    (err.map(|_| keep), expands, is_test)
}
