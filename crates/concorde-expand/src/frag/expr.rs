//! Expression extents. The scan stops at a depth-0 `,`, `;` or `=>` (the follow set of `expr`) or at the end. What
//! it has to understand is only what can hide such a token: delimiter groups (skipped whole), turbofish and `as`
//! types, qualified paths, closure parameter lists and return types.

use super::*;

pub fn can_begin_expr(r: &Rec, i: usize) -> bool {
    let (k, a) = (r.k(i), if i < r.end { r.v.aux[i] } else { 0 });
    match k {
        kind::IDENT => {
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
    if !can_begin_expr(r, start) {
        return NONE;
    }
    let mut i = start;
    // True when the next token starts an operand (so `|` opens a closure and `<` a qualified path).
    let mut prefix = true;
    while i < r.end {
        if is_term(r, i) {
            break;
        }
        let k = r.v.kind[i];
        if kind::is_open(k) {
            let g = r.after_group(i);
            if g == NONE {
                return NONE;
            }
            i = g as usize;
            prefix = false;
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
        } else if r.kw(i, KW_MOVE) || r.kw(i, KW_STATIC) || r.kw(i, KW_ASYNC) || r.kw(i, KW_CONST) || r.kw(i, KW_UNSAFE)
        {
            i += 1;
        } else if k == kind::PUNCT {
            // A glued operator is one step: the second `<` of `a << b` does not open a qualified path.
            let c = r.v.aux[i] as u8;
            i += glue_len(&r.v, i, r.end);
            prefix = c != b'?';
        } else {
            i += 1;
            prefix = false;
        }
    }
    i as u32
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
