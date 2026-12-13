//! `iter!(CLOSURE)` (`core::iter::iter`, iter_macro): rustc's `rustc_builtin_macros::iter` makes the closure a
//! coroutine-closure of the `gen` kind, whose call returns a `gen` block running the closure's body (its parameters
//! moved in, `lower_coroutine_body_with_moved_arguments`).
//!
//! The output is the closure with its body turned into a `gen` block: `|args| gen { BODY }` (`gen` written in the
//! expansion's context, a keyword whatever the caller's edition), and the parsed closure is flagged `arena::F_GEN`
//! (`driver/calls.rs`), which the checker and the lowerer read as "the parameters are moved into the body's
//! coroutine", as for an `async` closure. The coroutine borrows what the closure captured (by reference, unless the
//! body moves it), so a non-`move` closure can be called twice (`generator_capture_no_lend`). A `move` closure's body
//! is a `gen move` block instead: the coroutine takes the closure's captures by value, as rustc's by-move body does
//! for a coroutine-closure whose coroutine would borrow from it (such a closure is only `FnOnce` there).

use super::*;

pub fn expand(ex: &Expander, p: &mut BuiltinPlan, m: u32, call: &Call) -> Result<(), String> {
    let t = &ex.toks;
    let (mut lo, mut hi) = call.args;
    // An interpolated `$e:expr` keeps its invisible parentheses.
    while hi > lo + 1 && t.flags[lo] & F_INVIS != 0 && t.flags[hi - 1] & F_INVIS != 0 {
        lo += 1;
        hi -= 1;
    }
    let kw = |i: usize, s: u32| i < hi && t.kind[i] == kind::IDENT && t.flags[i] & F_RAW == 0 && t.aux[i] == s;
    let punct = |i: usize, c: u8| i < hi && t.kind[i] == kind::PUNCT && t.aux[i] == c as u32;
    let mut i = lo;
    let mv = kw(i, concorde_lex::sym::KW_MOVE);
    if mv {
        i += 1;
    }
    if !punct(i, b'|') {
        return Err("`iter!` body must be a closure".into());
    }
    // `||`, or `|` parameters `|` (a `|` inside the parameters is inside a group: or-patterns are parenthesized).
    let mut j = i + 1;
    if !(t.flags[i] & F_JOINT != 0 && punct(j, b'|')) {
        while j < hi && !punct(j, b'|') {
            j = if kind::is_open(t.kind[j]) { group_end(&t.view(), j, hi) + 1 } else { j + 1 };
        }
        if j >= hi {
            return Err("`iter!`: unclosed closure parameters".into());
        }
    }
    let body = j + 1;
    if punct(body, b'-') && t.flags[body] & F_JOINT != 0 && punct(body + 1, b'>') {
        return Err("`iter!` closures with a return type are not supported".into());
    }
    if body >= hi {
        return Err("`iter!`: the closure has no body".into());
    }
    let mut e = Emit::new(ex, p, call, m);
    e.copy(lo, body);
    e.ident("gen");
    if mv {
        e.ident("move");
    }
    if t.kind[body] == kind::OPEN_BRACE && group_end(&t.view(), body, hi) == hi - 1 {
        e.copy(body, hi);
    } else {
        e.open('{');
        e.copy(body, hi);
        e.close('}');
    }
    Ok(())
}
