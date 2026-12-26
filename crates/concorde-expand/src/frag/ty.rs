//! Types, paths, bounds and angle-bracket groups.

use super::*;

pub fn can_begin_type(r: &Rec, i: usize) -> bool {
    let (k, a) = (r.k(i), if i < r.end { r.v.aux[i] } else { 0 });
    match k {
        kind::IDENT => {
            r.raw(i)
                || !reserved(a)
                || matches!(a, KW_FOR | KW_IMPL | KW_FN | KW_UNSAFE | KW_EXTERN | KW_TYPEOF | KW_DYN)
                || matches!(a, KW_SELF_LOWER | KW_SELF_UPPER | KW_SUPER | KW_CRATE)
        }
        kind::OPEN_PAREN | kind::OPEN_BRACKET | kind::LIFETIME => true,
        kind::PUNCT => matches!(a as u8, b'!' | b'*' | b'&' | b'?' | b'<') || r.p2(i, b':', b':'),
        _ => false,
    }
}

/// After the `<` at `i`: the index just past the matching `>`, or `NONE`. `->` does not close, groups are skipped.
pub fn skip_angle(r: &Rec, mut i: usize) -> u32 {
    let mut depth = 0u32;
    while i < r.end {
        if r.p(i, b'<') {
            depth += 1;
        } else if r.p2(i, b'-', b'>') {
            i += 1;
        } else if r.p(i, b'>') {
            depth -= 1;
            if depth == 0 {
                return i as u32 + 1;
            }
        } else if r.open(i) {
            let c = r.ge(i);
            if c >= r.end {
                return NONE;
            }
            i = c;
        }
        i += 1;
    }
    NONE
}

/// Nesting limit of `dyn`/`impl` bound lists inside each other.
pub const DEPTH: u32 = 6;

const M_TYPE: u8 = 0;
const M_PATH: u8 = 1;
const M_BOUND: u8 = 2;
const M_RET: u8 = 3;

pub fn skip_ty(r: &Rec, i: usize) -> u32 {
    machine(r, i, M_TYPE)
}

pub fn skip_path(r: &Rec, i: usize) -> u32 {
    machine(r, i, M_PATH)
}

/// Types, paths and bound lists as one loop (the GPU version cannot recurse, and unrolling the recursion into
/// templates made the shader compiler's inlining explode). The only context that has to be remembered is "inside a
/// bound list" (`sp` of them): when a type completes there, a `+` continues the list. A return type (`-> T` after
/// `fn(..)` or `Fn(..)`) is always the end of what contains it, so it is just a jump back to `M_TYPE`.
fn machine(r: &Rec, mut i: usize, entry: u8) -> u32 {
    let mut mode = entry;
    let mut sp = 0u32;
    loop {
        match mode {
            M_TYPE => {
                loop {
                    if i >= r.end {
                        return NONE;
                    }
                    if r.p(i, b'&') {
                        i += 1;
                        if r.lifetime(i) {
                            i += 1;
                        }
                        if r.kw(i, KW_MUT) {
                            i += 1;
                        }
                    } else if r.p(i, b'*') {
                        if !(r.kw(i + 1, KW_CONST) || r.kw(i + 1, KW_MUT)) {
                            return NONE;
                        }
                        i += 2;
                    } else if r.kw(i, KW_FOR) && r.p(i + 1, b'<') {
                        let a = skip_angle(r, i + 1);
                        if a == NONE {
                            return NONE;
                        }
                        i = a as usize;
                    } else if r.kw(i, KW_UNSAFE) {
                        i += 1;
                    } else if r.kw(i, KW_EXTERN) {
                        i += 1;
                        if r.k(i) == kind::LIT_STR {
                            i += 1;
                        }
                    } else {
                        break;
                    }
                }
                let dyn_kw = r.kw(i, KW_DYN)
                    || (r.ident(i)
                        && r.v.aux[i] == KW_DYN
                        && r.v.flags[i] & F_RAW == 0
                        && (r.ident(i + 1)
                            || r.lifetime(i + 1)
                            || r.k(i + 1) == kind::OPEN_PAREN
                            || r.p(i + 1, b'?')));
                if dyn_kw || r.kw(i, KW_IMPL) {
                    if sp >= DEPTH {
                        return NONE;
                    }
                    sp += 1;
                    i += 1;
                    mode = M_BOUND;
                } else if r.kw(i, KW_FN) {
                    i += 1;
                    if r.k(i) != kind::OPEN_PAREN {
                        return NONE;
                    }
                    let g = r.after_group(i);
                    if g == NONE {
                        return NONE;
                    }
                    i = g as usize;
                    if r.p2(i, b'-', b'>') {
                        i += 2;
                    } else {
                        mode = M_RET;
                    }
                } else if r.p(i, b'!') || r.kw(i, UNDERSCORE) {
                    i += 1;
                    mode = M_RET;
                } else if r.kw(i, KW_TYPEOF) {
                    if !r.open(i + 1) {
                        return NONE;
                    }
                    let g = r.after_group(i + 1);
                    if g == NONE {
                        return NONE;
                    }
                    i = g as usize;
                    mode = M_RET;
                } else if r.k(i) == kind::OPEN_PAREN || r.k(i) == kind::OPEN_BRACKET {
                    let g = r.after_group(i);
                    if g == NONE {
                        return NONE;
                    }
                    i = g as usize;
                    mode = M_RET;
                } else {
                    mode = M_PATH;
                }
            }
            M_PATH => {
                if r.p(i, b'<') && !r.p2(i, b'<', b'=') {
                    let a = skip_angle(r, i);
                    if a == NONE || !r.p2(a as usize, b':', b':') {
                        return NONE;
                    }
                    i = a as usize + 2;
                } else if r.p2(i, b':', b':') {
                    i += 2;
                }
                mode = M_RET;
                loop {
                    if !r.ident(i) {
                        return NONE;
                    }
                    i += 1;
                    if r.p2(i, b':', b':') && (r.p(i + 2, b'<') || r.k(i + 2) == kind::OPEN_PAREN) {
                        i += 2;
                    }
                    if r.p(i, b'<') && !r.p2(i, b'<', b'=') {
                        let a = skip_angle(r, i);
                        if a == NONE {
                            return NONE;
                        }
                        i = a as usize;
                    } else if r.k(i) == kind::OPEN_PAREN {
                        let g = r.after_group(i);
                        if g == NONE {
                            return NONE;
                        }
                        i = g as usize;
                        if r.p2(i, b'-', b'>') {
                            // The return type ends the path.
                            i += 2;
                            mode = M_TYPE;
                            break;
                        }
                    }
                    if r.p2(i, b':', b':') && (r.ident(i + 2) || r.p(i + 2, b'<')) {
                        i += 2;
                        continue;
                    }
                    break;
                }
                if mode == M_RET && r.p(i, b'!') && r.open(i + 1) {
                    let g = r.after_group(i + 1);
                    if g == NONE {
                        return NONE;
                    }
                    i = g as usize;
                }
            }
            M_BOUND => {
                if r.lifetime(i) {
                    i += 1;
                    mode = M_RET;
                } else if r.kw(i, KW_USE) && r.p(i + 1, b'<') {
                    let a = skip_angle(r, i + 1);
                    if a == NONE {
                        return NONE;
                    }
                    i = a as usize;
                    mode = M_RET;
                } else {
                    if r.p(i, b'?') || r.p(i, b'!') {
                        i += 1;
                    }
                    if r.p(i, b'~') && r.kw(i + 1, KW_CONST) {
                        i += 2;
                    } else if r.k(i) == kind::OPEN_BRACKET && r.kw(i + 1, KW_CONST) {
                        let g = r.after_group(i);
                        if g == NONE {
                            return NONE;
                        }
                        i = g as usize;
                    } else if r.kw(i, KW_CONST) || r.kw(i, KW_ASYNC) {
                        i += 1;
                    }
                    if r.kw(i, KW_FOR) && r.p(i + 1, b'<') {
                        let a = skip_angle(r, i + 1);
                        if a == NONE {
                            return NONE;
                        }
                        i = a as usize;
                    }
                    if r.k(i) == kind::OPEN_PAREN {
                        let g = r.after_group(i);
                        if g == NONE {
                            return NONE;
                        }
                        i = g as usize;
                        mode = M_RET;
                    } else {
                        mode = M_PATH;
                    }
                }
            }
            _ => {
                // A type (or one bound) just ended at `i`.
                if sp == 0 {
                    return i as u32;
                }
                if r.p(i, b'+') && starts_bound(r, i + 1) {
                    i += 1;
                    mode = M_BOUND;
                } else {
                    sp -= 1;
                }
            }
        }
    }
}

fn starts_bound(r: &Rec, i: usize) -> bool {
    r.lifetime(i)
        || r.ident(i)
        || r.p(i, b'?')
        || r.p(i, b'~')
        || r.p(i, b'!')
        || r.p2(i, b':', b':')
        || r.open(i)
        || r.p(i, b'<')
}
