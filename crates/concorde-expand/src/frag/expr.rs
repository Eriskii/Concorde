//! Expression extents. The scan stops at a depth-0 `,`, `;` or `=>` (the follow set of `expr`), at the end, or where
//! rustc's parser ends the expression before them: at a token that starts an operand right after a complete one
//! (`$($e:expr)*` over `1 2 3` matches three expressions). What it has to understand is only what can hide such a
//! token: delimiter groups (skipped whole), turbofish and `as` types, qualified paths, closure parameter lists and
//! return types, keywords that take an operand, and the blocks of `if` / `while` / `match` / `for`.

use super::*;

pub fn can_begin_expr(r: &Rec, i: usize) -> bool {
    can_begin_expr_in(r, i, true)
}

/// Edition 2021 and earlier `expr` (`expr_2021` in 2024): rejects leading `const { .. }` and `_`.
pub fn can_begin_expr_2021(r: &Rec, i: usize) -> bool {
    can_begin_expr_in(r, i, false)
}

fn can_begin_expr_in(r: &Rec, i: usize, allow_2024: bool) -> bool {
    let (k, a) = (r.k(i), if i < r.end { r.v.aux[i] } else { 0 });
    match k {
        kind::IDENT => {
            if !allow_2024 && !r.raw(i) && (a == UNDERSCORE || a == KW_CONST) {
                return false;
            }
            r.raw(i)
                || !reserved(a)
                || matches!(
                    a,
                    KW_ASYNC
                        | KW_DO
                        | KW_BOX
                        | KW_BREAK
                        | KW_CONST
                        | KW_CONTINUE
                        | KW_FALSE
                        | KW_FOR
                        | KW_GEN
                        | KW_IF
                        | KW_LET
                        | KW_LOOP
                        | KW_MATCH
                        | KW_MOVE
                        | KW_RETURN
                        | KW_TRUE
                        | KW_TRY
                        | KW_UNSAFE
                        | KW_WHILE
                        | KW_YIELD
                        | KW_STATIC
                        | KW_BECOME
                        | KW_SELF_LOWER
                        | KW_SELF_UPPER
                        | KW_SUPER
                        | KW_CRATE
                        | KW_MACRO
                )
                || a == UNDERSCORE
        }
        kind::OPEN_PAREN | kind::OPEN_BRACKET | kind::OPEN_BRACE | kind::LIFETIME => true,
        kind::PUNCT => {
            matches!(a as u8, b'!' | b'-' | b'*' | b'|' | b'&' | b'<' | b'.' | b'#')
                && !(a as u8 == b'.' && !r.p2(i, b'.', b'.'))
                || r.p2(i, b':', b':')
        }
        k => kind::is_lit(k),
    }
}

fn is_term(r: &Rec, i: usize) -> bool {
    r.p(i, b',') || r.p(i, b';') || r.p2(i, b'=', b'>')
}

pub fn skip_expr(r: &Rec, start: usize) -> u32 {
    skip_expr_in(r, start, true)
}

pub fn skip_expr_2021(r: &Rec, start: usize) -> u32 {
    skip_expr_in(r, start, false)
}

fn skip_expr_in(r: &Rec, start: usize, allow_2024: bool) -> u32 {
    if !can_begin_expr_in(r, start, allow_2024) {
        return NONE;
    }
    let mut i = start;
    // True when the next token starts an operand (so `|` opens a closure and `<` a qualified path).
    let mut prefix = true;
    // The `if` / `while` / `match` / `for` whose block (their next `{` group) is still to come: a token after a
    // complete operand of their head does not end the expression (`for x in v {`, `if a {`).
    let mut heads = 0u32;
    // Inside a `let PAT =` or `for PAT in` pattern: `{ .. }` is a struct pattern, never the `if`/`while`/`for` body.
    let mut in_pat = false;
    // The immediately preceding token was a `..` range operator (`for i in 0.. { .. }`, `for _ in .. { .. }`).
    let mut after_range = false;
    // The complete operand before `i` ended with a group or a literal: a `{` cannot continue it (only a path takes a
    // struct literal's braces).
    let mut closed = false;
    while i < r.end {
        let next_brace = r.k(i) == kind::OPEN_BRACE && closed;
        // `continue 'a`: the label is the `continue`'s.
        let label = r.lifetime(i) && i > start && r.kw(i - 1, KW_CONTINUE);
        if is_term(r, i) || (!prefix && heads == 0 && ((starts_operand(r, i) && !label) || next_brace)) {
            break;
        }
        let k = r.v.kind[i];
        let prev_range = after_range;
        after_range = false;
        closed = false;
        if prefix && r.p(i, b'#') && r.k(i + 1) == kind::OPEN_BRACKET {
            // An outer attribute before an operand (`#[a] 1`, `x + #[a] 2`): the operand is still to come.
            match r.after_group(i + 1) {
                NONE => return NONE,
                g => i = g as usize,
            }
        } else if prefix && i > start && r.p(i - 1, b'&') && raw_borrow(r, i) {
            // `&raw const x`, `&raw mut x`.
            i += 2;
        } else if prefix && r.kw(i, KW_DO) && r.ident(i + 1) {
            // `do yeet x`.
            i += 2;
        } else if kind::is_open(k) {
            let g = r.after_group(i);
            if g == NONE {
                return NONE;
            }
            // A `{ .. }` closes an `if`/`while`/`match`/`for` head only after a complete condition/scrutinee/iterator
            // (or `..` range), never when `{ .. }` is a struct pattern (`if let S { f } = ..`, `for S { f } in ..`) or
            // a prefix block operand (`if const { .. }`, `if unsafe { .. }`, `if { .. }`, `else { .. }`).
            if k == kind::OPEN_BRACE && heads > 0 && !in_pat && (!prefix || prev_range) {
                heads -= 1;
            }
            i = g as usize;
            prefix = false;
            closed = true;
        } else if kind::is_close(k) {
            // The end of the enclosing group.
            break;
        } else if r.p(i, b'<') && prefix {
            let a = ty::skip_angle(r, i);
            if a == NONE {
                return NONE;
            }
            i = a as usize;
            prefix = false;
        } else if r.p2(i, b':', b':') && r.p(i + 2, b'<') {
            let a = ty::skip_angle(r, i + 2);
            if a == NONE {
                return NONE;
            }
            i = a as usize;
            prefix = false;
        } else if r.kw(i, KW_AS) {
            let t = ty::skip_ty(r, i + 1);
            if t == NONE {
                return NONE;
            }
            i = t as usize;
            prefix = false;
        } else if r.kw(i, KW_FOR) && r.p(i + 1, b'<') {
            let a = ty::skip_angle(r, i + 1);
            if a == NONE {
                return NONE;
            }
            i = a as usize;
        } else if r.p(i, b'|') && prefix {
            i = match closure_params(r, i) {
                NONE => return NONE,
                j => j as usize,
            };
            prefix = true;
        } else if r.p2(i, b'|', b'|') {
            // `||`: a closure without parameters in operand position, logical or otherwise.
            i += 2;
            if prefix {
                i = closure_ret(r, i);
                if i == NONE as usize {
                    return NONE;
                }
            }
            prefix = true;
        } else if r.kw(i, KW_MOVE)
            || r.kw(i, KW_STATIC)
            || r.kw(i, KW_ASYNC)
            || r.kw(i, KW_GEN)
            || r.kw(i, KW_CONST)
            || r.kw(i, KW_UNSAFE)
        {
            i += 1;
        } else if k == kind::PUNCT {
            // A glued operator is one step: the second `<` of `a << b` does not open a qualified path.
            let c = r.v.aux[i] as u8;
            let len = glue_len(&r.v, i, r.end);
            // A lone `:` is never an infix expression operator (`tag: expr` must not match `$e:expr`); keep `'label:`
            // (preceded by a lifetime). `::` has `len == 2`, and groups/closure params/types are skipped whole.
            if c == b':' && len == 1 && !(i > start && r.lifetime(i - 1)) {
                break;
            }
            if c == b'=' && len == 1 {
                in_pat = false;
            }
            after_range = c == b'.' && len == 2;
            i += len;
            prefix = c != b'?';
        } else if r.kw(i, KW_IF) || r.kw(i, KW_WHILE) || r.kw(i, KW_MATCH) || r.kw(i, KW_FOR) {
            let is_for = r.kw(i, KW_FOR);
            heads += 1;
            if is_for {
                in_pat = true;
            }
            i += 1;
            // Leading `|` of an or-pattern (`for | _x in ...`), not a closure parameter list.
            if is_for && r.p(i, b'|') && !r.p2(i, b'|', b'|') {
                i += 1;
            }
            prefix = true;
        } else if r.kw(i, KW_LET) {
            in_pat = true;
            i += 1;
            // Leading `|` of an or-pattern (`if let | Some(x) = ...`, `while let | A = ...`).
            if r.p(i, b'|') && !r.p2(i, b'|', b'|') {
                i += 1;
            }
            prefix = true;
        } else {
            if r.kw(i, KW_IN) {
                in_pat = false;
            }
            // A keyword that takes an operand (`return`, `break`, `let`, `else`, `in`, ...) leaves the expression
            // expecting one; a literal, a name, `true`, `self`, `.await`, `continue` complete one. A label does neither.
            prefix = match k {
                kind::LIFETIME => prefix,
                kind::IDENT => {
                    let a = r.v.aux[i];
                    !r.raw(i)
                        && reserved(a)
                        && !matches!(
                            a,
                            KW_TRUE
                                | KW_FALSE
                                | KW_SELF_LOWER
                                | KW_SELF_UPPER
                                | KW_CRATE
                                | KW_SUPER
                                | KW_AWAIT
                                | KW_CONTINUE
                        )
                }
                _ => false,
            };
            closed = kind::is_lit(k);
            i += 1;
        }
    }
    i as u32
}

/// `raw const` or `raw mut` at `i` (after a `&`).
fn raw_borrow(r: &Rec, i: usize) -> bool {
    r.ident(i) && !r.raw(i) && r.v.aux[i] == RAW && (r.kw(i + 1, KW_CONST) || r.kw(i + 1, KW_MUT))
}

/// Whether token `i`, right after a complete operand, starts another one (and so ends the expression before it): a
/// literal, a lifetime, a name or keyword other than `as`, `else` and `in`, which continue it, or an interpolated
/// fragment (an invisible group: rustc's parser takes no invisible delimiter for a call's parentheses, so in
/// `!div $n / 2` with `$n` an `expr` the expression is `!div`, and rand's `impl_fill_arrays!` arms that start with `!div`
/// match; taken for a call, `$n:expr` matched `!div($n) / 2`). (A `{` ends it too after a group or a literal:
/// `skip_expr`.)
fn starts_operand(r: &Rec, i: usize) -> bool {
    match r.k(i) {
        kind::LIFETIME => true,
        kind::IDENT => r.raw(i) || !matches!(r.v.aux[i], KW_AS | KW_ELSE | KW_IN),
        kind::OPEN_PAREN => r.v.flags[i] & F_INVIS != 0,
        k => kind::is_lit(k),
    }
}

/// At the opening `|` of closure parameters: index after the closing `|` and the optional `-> Ty`.
fn closure_params(r: &Rec, mut i: usize) -> u32 {
    i += 1;
    while i < r.end {
        if r.p(i, b'|') {
            let j = closure_ret(r, i + 1);
            return if j == NONE as usize { NONE } else { j as u32 };
        } else if r.p(i, b'<') {
            let a = ty::skip_angle(r, i);
            if a == NONE {
                return NONE;
            }
            i = a as usize;
        } else if r.open(i) {
            let g = r.after_group(i);
            if g == NONE {
                return NONE;
            }
            i = g as usize;
        } else {
            i += 1;
        }
    }
    NONE
}

fn closure_ret(r: &Rec, i: usize) -> usize {
    if r.p2(i, b'-', b'>') {
        let t = ty::skip_ty(r, i + 2);
        return if t == NONE { NONE as usize } else { t as usize };
    }
    i
}
