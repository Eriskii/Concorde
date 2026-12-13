//! Evaluation of cfg predicates over tokens: `all`, `any`, `not`, `key`, `key = "value"` and the literals `true` /
//! `false`. The predicate is a token range; groups are skipped with the parser's delimiter matches (`Toks::tm`).

use crate::cfgset::CfgSet;
use crate::toks::Toks;
use concorde_lex::TokenKind;

/// A malformed or unsupported predicate. Callers count these and treat the predicate as false.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfgError {
    /// Not an identifier where a predicate must start.
    ExpectedPredicate(u32),
    /// `all(`/`any(`/`not(` expected, or an unknown predicate function such as `version(..)`.
    UnknownFunction(u32),
    /// `key =` not followed by a string literal.
    ExpectedString(u32),
    /// `not` takes exactly one predicate.
    NotArity(u32),
    /// Tokens left over after a complete predicate.
    Trailing(u32),
}

/// Evaluates the predicate in tokens `lo..hi` (the whole range must be one predicate, a trailing comma allowed).
pub fn eval(t: &Toks, set: &CfgSet, lo: usize, hi: usize) -> Result<bool, CfgError> {
    let (v, next) = pred(t, set, lo, hi)?;
    let next = if t.is_punct(next, b',') && next < hi { next + 1 } else { next };
    if next != hi {
        return Err(CfgError::Trailing(next as u32));
    }
    Ok(v)
}

/// One predicate starting at `i`; returns its value and the index after it.
fn pred(t: &Toks, set: &CfgSet, i: usize, hi: usize) -> Result<(bool, usize), CfgError> {
    if i >= hi || !t.is(i, TokenKind::Ident) {
        return Err(CfgError::ExpectedPredicate(i as u32));
    }
    let name = t.text(i);
    if t.is_open(i + 1) && t.kind[i + 1] == TokenKind::OpenParen as u8 {
        let close = t.close(i + 1);
        // `version("1.50")` (`cfg_version`): the compiler's version (rustc's 1.99.1, or
        // `RUSTC_OVERRIDE_VERSION_STRING` as rustc reads it) is at least `major.minor[.patch]`, as the expander's
        // `cfg.rs` decides it (the loader stripped `#[cfg(not(version("1.51")))]` items as unknown predicates).
        if name == b"version" && close == i + 3 && t.is(i + 2, TokenKind::LitStr) {
            let v = t.str_value(i + 2).ok_or(CfgError::ExpectedString(i as u32 + 2))?;
            let ours = std::env::var("RUSTC_OVERRIDE_VERSION_STRING").unwrap_or_else(|_| "1.99.1".into());
            let holds = match (parse_version(&String::from_utf8_lossy(v)), parse_version(&ours)) {
                (Some(min), Some(cur)) => cur >= min,
                _ => false,
            };
            return Ok((holds, close + 1));
        }
        if !matches!(name, b"all" | b"any" | b"not") {
            return Err(CfgError::UnknownFunction(i as u32));
        }
        let (mut j, mut count) = (i + 2, 0usize);
        let (mut all, mut any, mut first) = (true, false, false);
        while j < close {
            let (v, next) = pred(t, set, j, close)?;
            all &= v;
            any |= v;
            if count == 0 {
                first = v;
            }
            count += 1;
            j = next;
            if t.is_punct(j, b',') {
                j += 1;
            } else if j != close {
                return Err(CfgError::Trailing(j as u32));
            }
        }
        let v = match name {
            b"all" => all,
            b"any" => any,
            b"not" if count == 1 => !first,
            b"not" => return Err(CfgError::NotArity(i as u32)),
            _ => return Err(CfgError::UnknownFunction(i as u32)),
        };
        return Ok((v, close + 1));
    }
    if t.is_punct(i + 1, b'=') && i + 2 < hi {
        let value = t.str_value(i + 2).ok_or(CfgError::ExpectedString(i as u32 + 2))?;
        return Ok((set.contains(name, Some(value)), i + 3));
    }
    let v = match name {
        b"true" => true,
        b"false" => false,
        _ => set.contains(name, None),
    };
    Ok((v, i + 1))
}

/// `major.minor` or `major.minor.patch` (rustc's `parse_version`; a pre-release or other suffix is not a version).
fn parse_version(s: &str) -> Option<[u16; 3]> {
    let s = s.split(['-', ' ']).next()?;
    let parts: Vec<&str> = s.split('.').collect();
    if !(2..=3).contains(&parts.len()) {
        return None;
    }
    let mut v = [0u16; 3];
    for (i, p) in parts.iter().enumerate() {
        v[i] = p.parse().ok()?;
    }
    Some(v)
}
