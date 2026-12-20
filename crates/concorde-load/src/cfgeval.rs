//! Evaluation of cfg predicates over tokens: `all`, `any`, `not`, `key`, `key = "value"` and the literals `true` /
//! `false`. The predicate is a token range; groups are skipped with the parser's delimiter matches (`Toks::tm`).

use crate::cfgset::CfgSet;
use crate::toks::Toks;
use concorde_lex::TokenKind;

/// Maximum nesting depth of `all(...)` / `any(...)` / `not(...)` predicates.
const MAX_DEPTH: usize = 256;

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
    /// Predicate nested deeper than `MAX_DEPTH`.
    TooDeep(u32),
}

/// Evaluates the predicate in tokens `lo..hi` (the whole range must be one predicate, a trailing comma allowed).
pub fn eval(t: &Toks, set: &CfgSet, lo: usize, hi: usize) -> Result<bool, CfgError> {
    let (v, next) = pred(t, set, lo, hi, 0)?;
    let next = if t.is_punct(next, b',') && next < hi { next + 1 } else { next };
    if next != hi {
        return Err(CfgError::Trailing(next as u32));
    }
    Ok(v)
}

/// One predicate starting at `i`; returns its value and the index after it.
fn pred(t: &Toks, set: &CfgSet, i: usize, hi: usize, depth: usize) -> Result<(bool, usize), CfgError> {
    if depth >= MAX_DEPTH {
        return Err(CfgError::TooDeep(i as u32));
    }
    if i >= hi || !t.is(i, TokenKind::Ident) {
        return Err(CfgError::ExpectedPredicate(i as u32));
    }
    let name = t.text(i);
    if i + 1 < hi && t.is_open(i + 1) && t.kind[i + 1] == TokenKind::OpenParen as u8 {
        let close = t.close(i + 1);
        if close >= hi {
            return Err(CfgError::Trailing(i as u32 + 1));
        }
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
            let (v, next) = pred(t, set, j, close, depth + 1)?;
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
    if i + 2 < hi && t.is_punct(i + 1, b'=') {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toks::NONE;

    #[test]
    fn deeply_nested_cfg_returns_too_deep_instead_of_stack_overflow() {
        // 400 nested `all(all(...))` (> MAX_DEPTH = 256)
        let depth = 400usize;
        let mut src = Vec::new();
        let (mut kind, mut flags, mut lo, mut hi, mut aux, mut tm) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut opens = Vec::new();
        for _ in 0..depth {
            let p = src.len() as u32;
            src.extend_from_slice(b"all");
            kind.push(TokenKind::Ident as u8);
            flags.push(0);
            lo.push(p);
            hi.push(src.len() as u32);
            aux.push(0);
            tm.push(NONE);
            let op_idx = kind.len();
            opens.push(op_idx);
            let p2 = src.len() as u32;
            src.push(b'(');
            kind.push(TokenKind::OpenParen as u8);
            flags.push(0);
            lo.push(p2);
            hi.push(src.len() as u32);
            aux.push(b'(' as u32);
            tm.push(NONE);
        }
        for op_idx in opens.into_iter().rev() {
            let cl_idx = kind.len();
            let p = src.len() as u32;
            src.push(b')');
            kind.push(TokenKind::CloseParen as u8);
            flags.push(0);
            lo.push(p);
            hi.push(src.len() as u32);
            aux.push(b')' as u32);
            tm.push(op_idx as u32);
            tm[op_idx] = cl_idx as u32;
        }
        let toks = Toks { kind: &kind, flags: &flags, lo: &lo, hi: &hi, aux: &aux, tm: &tm, src: &src };
        let set = CfgSet::default();
        assert!(matches!(eval(&toks, &set, 0, kind.len()), Err(CfgError::TooDeep(_))));
    }

    #[test]
    fn unclosed_paren_does_not_scan_past_hi() {
        let src = b"all(true";
        let kind = [TokenKind::Ident as u8, TokenKind::OpenParen as u8, TokenKind::Ident as u8];
        let flags = [0u8; 3];
        let lo = [0u32, 3, 4];
        let hi = [3u32, 4, 8];
        let aux = [0u32, b'(' as u32, 0];
        let tm = [NONE, NONE, NONE];
        let toks = Toks { kind: &kind, flags: &flags, lo: &lo, hi: &hi, aux: &aux, tm: &tm, src };
        let set = CfgSet::default();
        assert!(matches!(eval(&toks, &set, 0, 2), Err(CfgError::Trailing(1))));
        assert!(matches!(eval(&toks, &set, 0, 3), Err(CfgError::Trailing(1))));
    }
}
