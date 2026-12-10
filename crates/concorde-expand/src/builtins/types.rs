//! Type-position builtins: `pattern_type!(T is PAT)`.
//!
//! A pattern type has no syntax of its own in the arena: the expansion is the base type `T` (the tokens before the
//! depth-0 `is`, copied with their contexts), parsed as a type under the `TY_MACRO` node. The pattern stays in the
//! call's tokens; whoever needs the valid range (layout) reads it there (`concorde_ty::dump::pattern`).

use super::*;

pub fn expand(ex: &mut Expander, m: u32, id: u32, call: &Call) -> Result<(), String> {
    let _ = (m, id);
    let (lo, hi) = call.args;
    let is = base_end(ex, lo, hi).ok_or("pattern_type!: expected `TYPE is PATTERN`")?;
    for k in lo..is {
        ex.toks.copy_from(k, ex.toks.ctx[k]);
    }
    Ok(())
}

/// The depth-0 `is` that ends the base type of a `pattern_type!` argument list `lo..hi`.
pub fn base_end(ex: &Expander, lo: usize, hi: usize) -> Option<usize> {
    let t = &ex.toks;
    let mut i = lo;
    while i < hi {
        if t.kind[i] == kind::IDENT && t.flags[i] & F_RAW == 0 && ex.syms.text(&ex.src, t.aux[i]) == b"is" {
            return (i > lo).then_some(i);
        }
        i = if kind::is_open(t.kind[i]) { group_end(&t.view(), i, hi) + 1 } else { i + 1 };
    }
    None
}
