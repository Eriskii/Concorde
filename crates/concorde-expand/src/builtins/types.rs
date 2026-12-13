//! Type-position builtins: `pattern_type!(T is PAT)`, `view_type!(T.{ fields })`.
//!
//! A pattern type has no syntax of its own in the arena: the expansion is the base type `T` (the tokens before the
//! depth-0 `is`, copied with their contexts), parsed as a type under the `TY_MACRO` node. The pattern stays in the
//! call's tokens; whoever needs the valid range (layout) reads it there (`concorde_ty::dump::pattern`).

use super::*;

pub fn expand(ex: &Expander, p: &mut BuiltinPlan, m: u32, id: u32, call: &Call) -> Result<(), String> {
    let _ = (m, id);
    let (lo, hi) = call.args;
    let is = base_end(ex, lo, hi).ok_or("pattern_type!: expected `TYPE is PATTERN`")?;
    super::emit::copy_plain(p, lo, is);
    Ok(())
}

/// `view_type!(T.{ fields })` (view_types): the base type `T`, copied with its contexts. A view restricts which
/// fields a borrow may use, which the borrow checker reads; the value and its layout are `T`'s.
pub fn view(ex: &Expander, p: &mut BuiltinPlan, call: &Call) -> Result<(), String> {
    let (lo, hi) = call.args;
    let t = &ex.toks;
    let mut i = lo;
    while i < hi {
        if t.kind[i] == kind::PUNCT
            && t.aux[i] == b'.' as u32
            && i + 1 < hi
            && t.kind[i + 1] == kind::OPEN_BRACE
            && i > lo
        {
            super::emit::copy_plain(p, lo, i);
            return Ok(());
        }
        i = if kind::is_open(t.kind[i]) { group_end(&t.view(), i, hi) + 1 } else { i + 1 };
    }
    Err("view_type!: expected `TYPE.{ fields }`".into())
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
