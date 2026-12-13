//! Expression tokens as rustc's AST printer prints the expression (`pprust::expr_to_string`): the message of
//! `assert!`. It is `print::tokens_to_string` plus what needs the expression's shape, read off the tokens: no space
//! after a prefix operator (`-a`, `!a`, `&a`, `*a`, `&&a`) or inside a closure's `|..|` and generic arguments' `<..>`,
//! before a `:` that is not a path separator (`S { x: a }`, `|x: u8|`), between a closing delimiter and a call's
//! parentheses or an index's brackets (`(f)(a)`), or around the `<` of `Vec::<u8>` and after its `>`; a space after a
//! binary operator written joined to its operand (`a ==-1`) and before a `..` that follows one (`S { x, ..p }`).

use crate::print::{push_token, space_between};
use crate::tok::*;

const PREFIX: u8 = 1;
const CLOSURE_OPEN: u8 = 2;
const CLOSURE_CLOSE: u8 = 3;
const ANGLE_OPEN: u8 = 4;
const ANGLE_CLOSE: u8 = 5;
/// The second character of a multi-character operator (`&&`, `==`, `::`, ..).
const CONT: u8 = 6;

pub fn expr_to_string(t: &Toks, src: &Source, syms: &Symbols, lo: usize, hi: usize) -> String {
    let vis: Vec<usize> = (lo..hi).filter(|&i| t.flags[i] & F_INVIS == 0).collect();
    let p = |i: usize, c: u8| t.kind[i] == kind::PUNCT && t.aux[i] == c as u32;
    let joint = |i: usize| t.flags[i] & F_JOINT != 0;
    // Whether an operand starts after token `prev` (so `-`, `!`, `*`, `&`, `|` and `<` there are prefix forms).
    let operand_next = |prev: Option<usize>| match prev {
        None => true,
        Some(j) => match t.kind[j] {
            kind::PUNCT => !p(j, b'?'),
            k if kind::is_open(k) => true,
            kind::IDENT if t.flags[j] & F_RAW == 0 => matches!(
                syms.text(src, t.aux[j]),
                b"return"
                    | b"in"
                    | b"if"
                    | b"match"
                    | b"while"
                    | b"else"
                    | b"break"
                    | b"mut"
                    | b"as"
                    | b"move"
                    | b"let"
                    | b"const"
                    | b"yield"
                    | b"box"
            ),
            _ => false,
        },
    };
    let mut role = vec![0u8; vis.len()];
    for x in 0..vis.len() {
        if role[x] != 0 {
            continue;
        }
        let i = vis[x];
        let prev = x.checked_sub(1).map(|y| vis[y]);
        let pair =
            prev.filter(|&j| t.kind[j] == kind::PUNCT && joint(j) && t.kind[i] == kind::PUNCT).is_some_and(|j| {
                let (a, b) = (t.aux[j] as u8, t.aux[i] as u8);
                (a == b && matches!(a, b'&' | b'|' | b'<' | b'>' | b'.' | b':'))
                    || b == b'='
                    || (b == b'>' && matches!(a, b'-' | b'='))
            });
        if pair {
            // The second `&` of a prefix `&&` (two borrows) is a prefix operator too.
            role[x] = if role[x - 1] == PREFIX && p(i, b'&') { PREFIX } else { CONT };
        } else if p(i, b'<') && (prev.is_some_and(|j| p(j, b':')) || operand_next(prev)) {
            // Generic arguments after `::`, or a qualified path's `<T as Tr>`: mark the `<`s and `>`s inside.
            let (mut depth, mut group) = (0i32, 0i32);
            for y in x..vis.len() {
                let (k, j) = (t.kind[vis[y]], vis[y]);
                if kind::is_open(k) {
                    group += 1;
                } else if kind::is_close(k) {
                    group -= 1;
                    if group < 0 {
                        break;
                    }
                } else if group == 0 && p(j, b'<') {
                    depth += 1;
                    role[y] = ANGLE_OPEN;
                } else if group == 0 && p(j, b'>') && !(y > 0 && p(vis[y - 1], b'-') && joint(vis[y - 1])) {
                    depth -= 1;
                    role[y] = ANGLE_CLOSE;
                    if depth == 0 {
                        break;
                    }
                }
            }
        } else if (p(i, b'-') || p(i, b'!') || p(i, b'*') || p(i, b'&')) && operand_next(prev) {
            role[x] = PREFIX;
        } else if p(i, b'|') && operand_next(prev) {
            role[x] = CLOSURE_OPEN;
            let mut group = 0i32;
            for y in x + 1..vis.len() {
                let k = t.kind[vis[y]];
                if kind::is_open(k) {
                    group += 1;
                } else if kind::is_close(k) {
                    group -= 1;
                    if group < 0 {
                        break;
                    }
                } else if group == 0 && p(vis[y], b'|') {
                    role[y] = CLOSURE_CLOSE;
                    break;
                }
            }
        }
    }
    let mut s = String::new();
    for (x, &b) in vis.iter().enumerate() {
        if x > 0 {
            let a = vis[x - 1];
            let (ra, rb) = (role[x - 1], role[x]);
            let colon = p(b, b':') && !(joint(b) && b + 1 < hi && p(b + 1, b':')) && !(p(a, b':') && joint(a));
            let tight = matches!(ra, PREFIX | CLOSURE_OPEN | ANGLE_OPEN)
                || matches!(rb, CLOSURE_CLOSE | ANGLE_CLOSE)
                || (rb == ANGLE_OPEN && (t.kind[a] == kind::IDENT || p(a, b':')))
                || (ra == ANGLE_CLOSE && (t.kind[b] == kind::OPEN_PAREN || p(b, b':')))
                || colon
                || (kind::is_close(t.kind[a]) && matches!(t.kind[b], kind::OPEN_PAREN | kind::OPEN_BRACKET));
            let space = if tight {
                false
            } else if t.kind[a] == kind::PUNCT && joint(a) && rb != CONT {
                // A binary operator written joined to its operand (`a ==-1`): rustc prints the space.
                !(t.kind[b] == kind::PUNCT && matches!(t.aux[b] as u8, b',' | b';' | b'.' | b'?'))
                    && !kind::is_close(t.kind[b])
            } else if p(b, b'.') && joint(b) && b + 1 < hi && p(b + 1, b'.') && t.kind[a] == kind::PUNCT {
                // A range or a struct literal's base after an operator or a comma (`S { x, ..p }`).
                true
            } else {
                space_between(t, src, syms, a, b)
            };
            if space {
                s.push(' ');
            }
        }
        push_token(&mut s, t, src, syms, b);
    }
    s
}
