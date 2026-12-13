//! Visibility, attributes' meta, patterns, statements and items.

use super::*;

pub fn can_begin_pat(r: &Rec, i: usize) -> bool {
    let (k, a) = (r.k(i), if i < r.end { r.v.aux[i] } else { 0 });
    match k {
        kind::IDENT => {
            r.raw(i)
                || !reserved(a)
                || matches!(
                    a,
                    KW_BOX
                        | KW_REF
                        | KW_MUT
                        | KW_TRUE
                        | KW_FALSE
                        | KW_SELF_LOWER
                        | KW_SELF_UPPER
                        | KW_CRATE
                        | KW_SUPER
                        | KW_CONST
                )
                || a == UNDERSCORE
        }
        kind::OPEN_PAREN | kind::OPEN_BRACKET => true,
        kind::PUNCT => {
            matches!(a as u8, b'-' | b'&' | b'<' | b'|' | b'!') || r.p2(i, b'.', b'.') || r.p2(i, b':', b':')
        }
        k => kind::is_lit(k),
    }
}

const ITEM_KW: [u32; 14] = [
    KW_FN, KW_STRUCT, KW_ENUM, KW_TRAIT, KW_IMPL, KW_MOD, KW_USE, KW_CONST, KW_STATIC, KW_TYPE, KW_EXTERN, KW_UNSAFE,
    KW_ASYNC, KW_MACRO,
];

pub fn can_begin_item(r: &Rec, i: usize) -> bool {
    if r.p(i, b'#') {
        return true;
    }
    if r.k(i) != kind::IDENT {
        return r.p2(i, b':', b':');
    }
    let a = r.v.aux[i];
    // Any identifier can start a macro invocation or a path.
    r.raw(i)
        || !reserved(a)
        || ITEM_KW.contains(&a)
        || a == KW_PUB
        || a == KW_CRATE
        || a == KW_SELF_LOWER
        || a == KW_SUPER
}

pub fn skip_vis(r: &Rec, i: usize) -> u32 {
    // An empty `vis` fragment another macro passed on (`VF_EMPTY_GROUP`).
    if r.k(i) == kind::OPEN_PAREN
        && r.v.flags[i] & F_INVIS != 0
        && r.k(i + 1) == kind::CLOSE_PAREN
        && r.v.flags[i + 1] & F_INVIS != 0
    {
        return i as u32 + 2;
    }
    if !r.kw(i, KW_PUB) {
        return i as u32;
    }
    if r.k(i + 1) == kind::OPEN_PAREN {
        let c = r.ge(i + 1);
        if c < r.end {
            let n = c - (i + 1) - 1;
            let restricted = (n == 1 && (r.kw(i + 2, KW_CRATE) || r.kw(i + 2, KW_SELF_LOWER) || r.kw(i + 2, KW_SUPER)))
                || (n >= 2 && r.kw(i + 2, KW_IN));
            if restricted {
                return c as u32 + 1;
            }
        }
    }
    i as u32 + 1
}

/// `path`, `path(..)`, `path[..]`, `path{..}` or `path = expr`, or `unsafe(..)`.
pub fn skip_meta(r: &Rec, mut i: usize) -> u32 {
    if r.kw(i, KW_UNSAFE) && r.k(i + 1) == kind::OPEN_PAREN {
        return r.after_group(i + 1);
    }
    if r.p2(i, b':', b':') {
        i += 2;
    }
    loop {
        if !r.ident(i) {
            return NONE;
        }
        i += 1;
        if r.p2(i, b':', b':') {
            i += 2;
        } else {
            break;
        }
    }
    if r.open(i) {
        return r.after_group(i);
    }
    if r.p(i, b'=') && !r.joint(i) {
        return expr_end(r, i + 1);
    }
    i as u32
}

fn expr_end(r: &Rec, i: usize) -> u32 {
    super::expr::skip_expr(r, i)
}

/// Patterns end at a depth-0 `,`, `=>`, `=` (but not the one of `..=`), `if` or `in`, and for `pat_param` also at
/// `|`. Turbofish and qualified paths are skipped so their commas do not count.
pub fn skip_pat(r: &Rec, start: usize, top_or: bool) -> u32 {
    if !can_begin_pat(r, start) {
        return NONE;
    }
    let mut i = start;
    while i < r.end {
        if r.p(i, b',') || r.p2(i, b'=', b'>') || r.kw(i, KW_IF) || r.kw(i, KW_IN) || kind::is_close(r.k(i)) {
            break;
        }
        if r.p(i, b'=') && !(i > start && r.p(i - 1, b'.') && r.joint(i - 1)) {
            break;
        }
        if !top_or && r.p(i, b'|') {
            break;
        }
        if r.open(i) {
            let g = r.after_group(i);
            if g == NONE {
                return NONE;
            }
            i = g as usize;
        } else if r.p(i, b'<') {
            let a = super::ty::skip_angle(r, i);
            if a == NONE {
                return NONE;
            }
            i = a as usize;
        } else {
            i += 1;
        }
    }
    i as u32
}

fn skip_attrs(r: &Rec, mut i: usize) -> usize {
    while r.p(i, b'#') {
        let mut j = i + 1;
        if r.p(j, b'!') {
            j += 1;
        }
        if r.k(j) != kind::OPEN_BRACKET {
            break;
        }
        let g = r.after_group(j);
        if g == NONE {
            break;
        }
        i = g as usize;
    }
    i
}

/// Does an item (rather than an expression) start at `i`, after attributes and visibility?
fn item_ahead(r: &Rec, i: usize) -> bool {
    let a = if r.ident(i) { r.v.aux[i] } else { return false };
    let next_kw = |k: usize, s: u32| r.kw(k, s);
    match a {
        KW_FN | KW_STRUCT | KW_ENUM | KW_TRAIT | KW_IMPL | KW_MOD | KW_USE | KW_STATIC | KW_TYPE | KW_MACRO => true,
        KW_EXTERN => true,
        KW_CONST => {
            !(r.k(i + 1) == kind::OPEN_BRACE || r.kw(i + 1, KW_MOVE) || r.p(i + 1, b'|') || r.p2(i + 1, b'|', b'|'))
                || next_kw(i + 1, KW_FN)
        }
        KW_UNSAFE => {
            next_kw(i + 1, KW_FN) || next_kw(i + 1, KW_IMPL) || next_kw(i + 1, KW_TRAIT) || next_kw(i + 1, KW_EXTERN)
        }
        KW_ASYNC => next_kw(i + 1, KW_FN) || (next_kw(i + 1, KW_UNSAFE) && next_kw(i + 2, KW_FN)),
        MACRO_RULES => r.p(i + 1, b'!'),
        UNION | AUTO | DEFAULT | SAFE => r.ident(i + 1) && !r.p(i + 1, b'!'),
        _ => false,
    }
}

/// Items end at the first depth-0 `;` or `{..}` group for fn, struct, enum, trait, impl, mod, extern blocks and
/// macro definitions, and at a depth-0 `;` for use, type, const, static and extern crate. A macro invocation ends
/// at its brace group or at its `;`.
pub fn skip_item(r: &Rec, start: usize) -> u32 {
    let mut i = skip_attrs(r, start);
    i = skip_vis(r, i) as usize;
    let head = i;
    if !r.ident(head) {
        return NONE;
    }
    // Macro invocation: `path ! group [;]`.
    let mut j = head;
    if r.p2(j, b':', b':') {
        j += 2;
    }
    while r.ident(j) && r.p2(j + 1, b':', b':') {
        j += 3;
    }
    if r.ident(j) && r.p(j + 1, b'!') && r.open(j + 2) && !r.kw(j, MACRO_RULES) {
        let g = r.after_group(j + 2);
        if g == NONE {
            return NONE;
        }
        return if r.k(j + 2) == kind::OPEN_BRACE || !r.p(g as usize, b';') { g } else { g + 1 };
    }
    // The keyword that decides the shape.
    let mut k = head;
    loop {
        let a = if r.ident(k) { r.v.aux[k] } else { return NONE };
        match a {
            KW_UNSAFE | KW_ASYNC | SAFE | AUTO | DEFAULT | KW_PUB => k += 1,
            KW_CONST
                if r.kw(k + 1, KW_FN)
                    || r.kw(k + 1, KW_UNSAFE)
                    || r.kw(k + 1, KW_ASYNC)
                    || r.kw(k + 1, KW_EXTERN)
                    || r.kw(k + 1, KW_IMPL)
                    || r.kw(k + 1, KW_TRAIT) =>
            {
                k += 1
            }
            KW_EXTERN if r.k(k + 1) == kind::LIT_STR || r.kw(k + 1, KW_FN) || r.kw(k + 1, KW_UNSAFE) => {
                k += 1;
                if r.k(k) == kind::LIT_STR {
                    k += 1;
                }
                // `extern "C" { .. }`: an extern block.
                if r.k(k) == kind::OPEN_BRACE {
                    break;
                }
            }
            _ => break,
        }
    }
    let semi_only = r.kw(k, KW_USE)
        || r.kw(k, KW_TYPE)
        || r.kw(k, KW_STATIC)
        || r.kw(k, KW_CONST)
        || (r.kw(k, KW_EXTERN) && r.kw(k + 1, KW_CRATE));
    let mut i = k;
    while i < r.end {
        if kind::is_close(r.k(i)) {
            break;
        }
        if r.p(i, b';') {
            return i as u32 + 1;
        }
        if r.open(i) {
            let g = r.after_group(i);
            if g == NONE {
                return NONE;
            }
            if !semi_only && r.k(i) == kind::OPEN_BRACE {
                return g;
            }
            i = g as usize;
        } else if !semi_only && r.p(i, b'<') {
            let a = super::ty::skip_angle(r, i);
            if a == NONE {
                return NONE;
            }
            i = a as usize;
        } else {
            i += 1;
        }
    }
    i as u32
}

pub fn skip_stmt(r: &Rec, start: usize) -> u32 {
    // The empty statement.
    if r.p(start, b';') {
        return start as u32 + 1;
    }
    let i = skip_attrs(r, start);
    let after_vis = skip_vis(r, i) as usize;
    if r.kw(after_vis, KW_LET) {
        let mut j = after_vis;
        while j < r.end && !r.p(j, b';') && !kind::is_close(r.k(j)) {
            j = if r.open(j) {
                match r.after_group(j) {
                    NONE => return NONE,
                    g => g as usize,
                }
            } else {
                j + 1
            };
        }
        return j as u32;
    }
    if item_ahead(r, after_vis) || r.kw(i, KW_PUB) {
        return skip_item(r, start);
    }
    super::expr::skip_expr(r, i)
}

/// A `guard` fragment: `if` and the condition of a match guard (`let` chains included), which ends where an
/// expression does, at a depth-0 `=>`, `,` or `;` or the end. `NONE` without a condition.
pub fn skip_guard(r: &Rec, i: usize) -> u32 {
    let mut j = i + 1;
    while j < r.end && !r.p(j, b',') && !r.p(j, b';') && !r.p2(j, b'=', b'>') && !kind::is_close(r.k(j)) {
        j = if r.open(j) {
            match r.after_group(j) {
                NONE => return NONE,
                g => g as usize,
            }
        } else {
            j + 1
        };
    }
    if j == i + 1 { NONE } else { j as u32 }
}
