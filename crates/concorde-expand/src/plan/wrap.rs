//! How a substituted fragment is wrapped (invisible parentheses and angle brackets) and the text of `${concat}` pieces.

use super::{VF_EMPTY_GROUP, VF_LT_AFTER, VF_PATH_PREFIX};
use crate::frag::{Rec, ty};
use crate::isa::*;
use crate::tok::*;
use concorde_lex::sym::*;

/// How a substituted fragment is wrapped.
pub(super) enum Wrap {
    None,
    Paren,
    Angle,
}

/// Single-pass check for plain `a::b::c` paths (`IDENT` / `:` tokens with no two adjacent `IDENT`s).
#[inline]
fn is_plain_path(t: &Toks, lo: usize, hi: usize) -> bool {
    let mut prev_ident = false;
    for i in lo..hi {
        let k = t.kind[i];
        if k == kind::IDENT {
            if prev_ident {
                return false;
            }
            prev_ident = true;
        } else if k == kind::PUNCT && t.aux[i] == b':' as u32 {
            prev_ident = false;
        } else {
            return false;
        }
    }
    true
}

#[inline]
pub(super) fn wrap_for(fk: u32, flags: u32, t: &Toks, lo: usize, hi: usize) -> Wrap {
    let n = hi - lo;
    match fk {
        FK_EXPR | FK_EXPR_2021 => {
            if n <= 1 {
                return Wrap::None;
            }
            let v = t.view();
            // Atomic: one delimited group, or a path (identifiers joined by `::`: two identifiers in a
            // row are not a path, `x as f32` is a cast that `&$e` must not split).
            let atomic = (kind::is_open(t.kind[lo]) && t.kind[lo] != kind::OPEN_BRACE && group_end(&v, lo, hi) == hi - 1)
                || is_plain_path(t, lo, hi);
            if atomic || block_like(t, &v, lo, hi) { Wrap::None } else { Wrap::Paren }
        }
        // `1 as $t << n`: the invisible group ends the type (twin: `plan.metal`).
        FK_TY if flags & VF_LT_AFTER != 0 && n > 0 => Wrap::Paren,
        // Without a trailing `::` (`VF_PATH_PREFIX == 0`), a `ty` fragment never needs angle brackets and only needs
        // invisible parens for `dyn`/`impl`/`for` types — skipping `ty::skip_path`, `<` scan, and `group_end`.
        FK_TY if flags & VF_PATH_PREFIX == 0 => {
            if n > 0 && t.kind[lo] == kind::IDENT && matches!(t.aux[lo], KW_DYN | KW_IMPL | KW_FOR) {
                Wrap::Paren
            } else {
                Wrap::None
            }
        }
        FK_TY => {
            let v = t.view();
            let rec = Rec { v, end: hi };
            let plain = n > 0
                && t.kind[lo] == kind::IDENT
                && !matches!(t.aux[lo], KW_DYN | KW_IMPL | KW_FN | KW_FOR | KW_UNSAFE | KW_EXTERN)
                && ty::skip_path(&rec, lo) == hi as u32;
            let generic = (lo..hi).any(|i| t.kind[i] == kind::PUNCT && t.aux[i] == b'<' as u32);
            let group = n > 0 && kind::is_open(t.kind[lo]) && group_end(&v, lo, hi) == hi - 1;
            if plain && !generic || group { Wrap::None } else { Wrap::Angle }
        }
        FK_LITERAL if n == 2 && t.kind[lo] == kind::PUNCT => Wrap::Paren,
        FK_VIS if n == 0 && flags & VF_EMPTY_GROUP != 0 => Wrap::Paren,
        _ => Wrap::None,
    }
}

/// Whether tokens `lo`, `lo + 1` are an empty invisible group (an empty `vis` passed on: `skip_vis`). GPU twin:
/// `empty_group` in `plan.metal`.
#[inline]
pub(super) fn empty_group(t: &Toks, lo: usize) -> bool {
    lo + 1 < t.kind.len()
        && t.kind[lo] == kind::OPEN_PAREN
        && t.flags[lo] & F_INVIS != 0
        && t.kind[lo + 1] == kind::CLOSE_PAREN
        && t.flags[lo + 1] & F_INVIS != 0
}

/// Whether tokens `lo..hi` are one block-like expression ending at `hi`: a block (also `unsafe`, `const`, labeled),
/// `loop`, `while`, `for`, `match`, or `if` with its `else` chain (rustc's `expr_requires_semi_to_be_stmt` is false for
/// it). rustc decides statement and match-arm boundaries looking through an interpolated expression's invisible
/// delimiters (`{ $e |x| x }` with `$e` = `if c {}` is a statement and a closure); without delimiters the parser
/// decides the same, and elsewhere such an expression is self-delimiting. GPU twin: `block_like` in `plan.metal`.
fn block_like(t: &Toks, v: &TokView<'_>, lo: usize, hi: usize) -> bool {
    let kw = |i: usize, k: u32| i < hi && t.kind[i] == kind::IDENT && t.aux[i] == k;
    // The group at `i` is a brace group that ends the fragment.
    let last = |i: usize| i < hi && t.kind[i] == kind::OPEN_BRACE && group_end(v, i, hi) == hi - 1;
    // The first brace at depth 0 from `i` (other groups skipped whole): where a condition or scrutinee ends.
    let body = |mut i: usize| -> usize {
        while i < hi {
            if t.kind[i] == kind::OPEN_BRACE {
                return i;
            }
            i = if kind::is_open(t.kind[i]) { group_end(v, i, hi) + 1 } else { i + 1 };
        }
        hi
    };
    let mut i = lo;
    if i + 1 < hi && t.kind[i] == kind::LIFETIME && t.kind[i + 1] == kind::PUNCT && t.aux[i + 1] == b':' as u32 {
        i += 2;
    }
    if i >= hi {
        return false;
    }
    if t.kind[i] == kind::OPEN_BRACE {
        return last(i);
    }
    if kw(i, KW_UNSAFE) || kw(i, KW_CONST) || kw(i, KW_LOOP) {
        return last(i + 1);
    }
    let binder = i + 1 < hi && t.kind[i + 1] == kind::PUNCT && t.aux[i + 1] == b'<' as u32;
    if kw(i, KW_WHILE) || kw(i, KW_MATCH) || (kw(i, KW_FOR) && !binder) {
        return last(body(i + 1));
    }
    if kw(i, KW_IF) {
        // Each round passes an `if`, its condition and block: at most `hi - lo` rounds.
        let mut j = i;
        for _ in lo..hi {
            let b = body(j + 1);
            if b >= hi {
                return false;
            }
            let e = group_end(v, b, hi);
            if e + 1 == hi {
                return true;
            }
            if !kw(e + 1, KW_ELSE) {
                return false;
            }
            if !kw(e + 2, KW_IF) {
                return last(e + 2);
            }
            j = e + 2;
        }
    }
    false
}

pub(super) fn push_piece_text(t: &Toks, src: &Source, i: usize, out: &mut Vec<u8>) {
    let raw = src.text(t.lo[i], t.hi[i]);
    let append_trimmed = |s: &str, out: &mut Vec<u8>| {
        let trimmed = match t.kind[i] {
            kind::LIT_STR => s.trim_matches('"'),
            _ => s.trim_start_matches("r#"),
        };
        out.extend_from_slice(trimmed.as_bytes());
    };
    if let Ok(s) = std::str::from_utf8(raw) {
        append_trimmed(s, out);
    } else {
        let lossy = String::from_utf8_lossy(raw);
        append_trimmed(&lossy, out);
    }
}
