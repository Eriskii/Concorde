//! Type-position builtins: `pattern_type!(T is PAT)`, `view_type!(T.{ fields })`, `field_of!(T, field)`, and
//! `type_ascribe!(e, T)` (an expression, whose type is written).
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

/// `field_of!(T, field)` / `field_of!(Enum, Variant.field)` (field_projections; core's `macro field_of`, whose body is
/// builtin syntax): the container type `T`, parsed under the `TY_MACRO` node, which stays (`concorde-front`'s splice,
/// `concorde-check`'s flattener); the field path stays in the call's tokens (`field_of_path`), and the checker makes
/// the type `FieldRepresentingType<T, VARIANT, FIELD>` (docs/TYPES.md rule 520).
pub fn field_of(ex: &Expander, p: &mut BuiltinPlan, call: &Call) -> Result<(), String> {
    let (lo, hi) = call.args;
    let end = container_end(ex, lo, hi).ok_or("field_of!: expected `TYPE, FIELD`")?;
    super::emit::copy_plain(p, lo, end);
    Ok(())
}

/// `type_ascribe!(e, T)` (type_ascription; core's `macro type_ascribe`, whose body is builtin syntax): `(e) as T`,
/// which `concorde-check`'s flattener makes a parenthesized `e` of type `T` (an `E_PAREN` with `F_ASCRIBE`: `e` must
/// have type `T`, and stays a place if it is one, `type_ascribe!(v, Vec<u8>) = ..`).
pub fn type_ascribe(ex: &Expander, p: &mut BuiltinPlan, m: u32, call: &Call) -> Result<(), String> {
    let (lo, hi) = call.args;
    let t = &ex.toks;
    let comma = |i: usize| i < hi && t.kind[i] == kind::PUNCT && t.aux[i] == b',' as u32;
    let r = crate::frag::Rec { v: t.view(), end: hi };
    let e = crate::frag::expr::skip_expr(&r, lo) as usize;
    if e == NONE as usize || !comma(e) {
        return Err("type_ascribe!: expected `EXPR, TYPE`".into());
    }
    let ty_hi = if hi > e + 1 && comma(hi - 1) { hi - 1 } else { hi };
    if ty_hi <= e + 1 {
        return Err("type_ascribe!: expected a type".into());
    }
    let mut out = super::emit::Emit::new(ex, p, call, m);
    out.open('(');
    out.copy(lo, e);
    out.close(')');
    out.ident("as");
    out.copy(e + 1, ty_hi);
    Ok(())
}

/// The end of the container type of `field_of!`'s arguments `lo..hi` (its depth-0 `,`).
fn container_end(ex: &Expander, lo: usize, hi: usize) -> Option<usize> {
    let r = crate::frag::Rec { v: ex.toks.view(), end: hi };
    let e = crate::frag::ty::skip_ty(&r, lo);
    (e != NONE
        && (e as usize) < hi
        && ex.toks.kind[e as usize] == kind::PUNCT
        && ex.toks.aux[e as usize] == b',' as u32)
        .then_some(e as usize)
}

/// One step of a `field_of!` path: a name (its symbol) or a tuple index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Member {
    Name(u32),
    Index(u32),
}

/// The field path of the `field_of!` call `node` (a `TY_MACRO`): `(variant, field)` for `Variant.field`, `(None,
/// field)` for `field`. `None` when it is neither (more than one field, rustc's "only a single field is supported").
pub fn field_of_path(ex: &Expander, node: usize) -> Option<(Option<Member>, Member)> {
    let a = &ex.arena;
    let d = a.children(node).filter(|&c| a.kind(c) == crate::arena::k::DELIM).last()?;
    let (lo, hi) = (a.tok_lo[d] as usize + 1, a.tok_hi[d] as usize - 1);
    let t = &ex.toks;
    // Through invisible parentheses (a `$f:expr` / `$t:ty` passed in), and an optional trailing comma.
    let mut i = container_end(ex, lo, hi)? + 1;
    let mut end = hi;
    if end > i && t.kind[end - 1] == kind::PUNCT && t.aux[end - 1] == b',' as u32 {
        end -= 1;
    }
    let mut parts = vec![];
    while i < end {
        match t.kind[i] {
            kind::IDENT => parts.push(Member::Name(t.aux[i])),
            kind::LIT_INT => {
                let s = ex.src.text(t.lo[i], t.hi[i]);
                parts.push(Member::Index(std::str::from_utf8(s).ok()?.parse().ok()?));
            }
            kind::PUNCT if t.aux[i] == b'.' as u32 => {}
            kind::OPEN_PAREN | kind::CLOSE_PAREN if t.flags[i] & F_INVIS != 0 => {}
            _ => return None,
        }
        i += 1;
    }
    match parts[..] {
        [f] => Some((None, f)),
        [v, f] => Some((Some(v), f)),
        _ => None,
    }
}
