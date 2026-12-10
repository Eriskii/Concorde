//! `Chk::fire_pat` as a kernel rule (see `rules.rs`). Binding a name by reference (`ref x`, or a default binding mode
//! of `ref`), a pattern whose type needs fresh variables, and struct fields whose types need substitution go to the
//! CPU path, which interns.

use super::out::{Out, WAIT, st};
use super::rules::field_ty;
use super::tys::{Fuel, Snap};
use crate::ast::{NONE, k, lit};
use crate::cx::Pending;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

/// Longest chain of references a pattern peels.
pub const FUEL_PEEL: u32 = 64;

/// `set_child`: the sub-pattern `c` matches `t` in binding mode `mode`.
fn set_child(s: &Snap, o: &mut Out, c: u32, t: u32, mode: u32) {
    o.eq(s.pexp[c as usize], t);
    o.bm(c, mode);
}

/// `bind_node`: a binding by value; by reference interns `&x` (CPU path).
fn bind_node(s: &Snap, o: &mut Out, g: u32, x: u32, mode: u32) {
    if mode != 0 {
        return o.cpu();
    }
    o.eq(s.ty[g as usize], x);
}

/// `path_def_of`: the def a `PAT_PATH` (own, or the first child of a tuple-struct / struct pattern) resolved to.
fn path_def_of(s: &Snap, kids: &[u32], g: u32) -> u32 {
    let pn = if s.ast.kind[g as usize] == k::PAT_PATH as u32 {
        g
    } else {
        match kids.first() {
            Some(&c) if s.ast.kind[c as usize] == k::PAT_PATH as u32 => c,
            _ => return NONE,
        }
    };
    let r = s.ast.res[pn as usize];
    if r == 0 || s.ast.rest[pn as usize] & 0xFF != 0 || res::class(r) != res::DEF {
        return NONE;
    }
    res::payload(r)
}

fn mode_of(fl: u32, m: u32) -> u32 {
    if fl & k::F_PAT_REF != 0 { if fl & k::F_PAT_MUT != 0 { 2 } else { 1 } } else { m }
}

pub fn fire_pat(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let g = p.node;
    let kd = s.ast.kind[g as usize];
    let x = s.pexp[g as usize];
    let m = s.bm[g as usize] as u32;
    if m == 255 {
        return o.set(WAIT);
    }
    let t = s.ty[g as usize];
    let mut kids = vec![];
    if !s.ast.kids(g, &mut kids) {
        return o.cpu();
    }
    f.iters += kids.len() as u32;
    let mut path_def = NONE;
    if kd == k::PAT_IDENT as u32 {
        let rr = s.ast.res[g as usize];
        if rr != 0 && res::class(rr) == res::DEF {
            path_def = res::payload(rr);
        } else {
            bind_node(s, o, g, x, mode_of(s.ast.flags[g as usize], m));
            for &c in &kids {
                set_child(s, o, c, x, m);
            }
            return o.done();
        }
    }
    if kd == k::PAT_PAREN as u32 || kd == k::PAT_OR as u32 {
        for &c in &kids {
            set_child(s, o, c, x, m);
        }
        o.eq(t, x);
        return o.done();
    }
    if kd == k::PAT_REF as u32 {
        let Some(xs) = s.head(x, f) else {
            // Phase 1 makes up `&?T` (interns).
            return if s.phase >= 1 { o.cpu() } else { o.set(WAIT) };
        };
        if !matches!(s.kind(xs), tk::REF | tk::REF_MUT) {
            o.eq(t, x);
            return o.done();
        }
        set_child(s, o, kids[0], s.ent(xs)[1], 0);
        o.eq(t, xs);
        return o.done();
    }
    let def_kind = |d: u32| s.st.kind(d);
    let no_peel = if kd == k::PAT_LIT as u32 {
        matches!(s.ast.lit[g as usize] as u8, lit::STR | lit::BYTESTR)
    } else if kd == k::PAT_PATH as u32 {
        let d = path_def_of(s, &kids, g);
        d != NONE && matches!(def_kind(d), dk::CONST | dk::ASSOC_CONST)
    } else {
        path_def != NONE && matches!(def_kind(path_def), dk::CONST | dk::ASSOC_CONST | dk::STATIC)
    };
    let mut xs = match s.head(x, f) {
        Some(h) => h,
        None if s.phase >= 1 => s.shallow(x, f),
        None => return o.set(WAIT),
    };
    let mut mode = m;
    let mut peeled = 0;
    let mut peel_done = no_peel;
    for _ in 0..FUEL_PEEL {
        if peel_done || !matches!(s.kind(xs), tk::REF | tk::REF_MUT) {
            peel_done = true;
            break;
        }
        let e = s.ent(xs);
        mode = if e[0] == tk::REF || mode == 1 { 1 } else { 2 };
        xs = s.shallow(e[1], f);
        peeled += 1;
        f.iters += 1;
    }
    if !peel_done {
        return o.cpu();
    }
    if peeled > 0 {
        o.padj(peeled);
    }
    let pt = xs;
    if kd == k::PAT_TUPLE as u32 {
        let rest = kids.iter().position(|&c| s.ast.kind[c as usize] == k::PAT_REST as u32);
        if s.kind(pt) == tk::TUPLE {
            let l = s.ent(pt)[1];
            relate_seq(s, o, &kids, l, rest, mode);
            o.eq(t, pt);
            return o.done();
        }
        if s.is_infer(pt) && rest.is_none() {
            // A tuple of fresh variables (interns).
            return o.cpu();
        }
        if s.is_infer(pt) {
            return o.set(WAIT);
        }
        o.mismatch();
        return o.done();
    }
    let adt_like = [k::PAT_TUPLE_STRUCT, k::PAT_STRUCT, k::PAT_PATH, k::PAT_IDENT].map(|x| x as u32);
    if adt_like.contains(&kd) {
        let d = if path_def != NONE { path_def } else { path_def_of(s, &kids, g) };
        if d == NONE {
            return o.cpu();
        }
        match def_kind(d) {
            dk::CONST | dk::ASSOC_CONST | dk::STATIC => {
                o.eq(pt, s.st.ty_of[d as usize]);
                o.eq(t, pt);
                return o.done();
            }
            dk::STRUCT | dk::VARIANT | dk::UNION => {}
            _ => return o.cpu(),
        }
        let adt = s.st.adt_of(d);
        if !(s.kind(pt) == tk::ADT && s.ent(pt)[1] == adt) {
            // `complete_args_infer` makes fresh arguments (interns).
            return o.cpu();
        }
        let args = s.ent(pt)[2];
        let fields = s.st.fields(d);
        f.iters += fields.len() as u32;
        let mut ftys = Vec::with_capacity(fields.len());
        for &fd in fields {
            match field_ty(s, s.st.ty_of[fd as usize], args) {
                Some(ft) => ftys.push(ft),
                None => return o.cpu(),
            }
        }
        if kd == k::PAT_TUPLE_STRUCT as u32 {
            let sub = &kids[1..];
            let rest = sub.iter().position(|&c| s.ast.kind[c as usize] == k::PAT_REST as u32);
            relate_seq_tys(s, o, sub, &ftys, rest, mode);
        } else if kd == k::PAT_STRUCT as u32 {
            for &c in &kids[1..] {
                if s.ast.kind[c as usize] != k::PAT_FIELD as u32 {
                    continue;
                }
                let name = s.ast.payload[c as usize];
                let Some(fi) = fields.iter().position(|&x| s.st.def_name[x as usize] == name) else {
                    return o.cpu();
                };
                let fl = s.ast.flags[c as usize];
                if fl & k::F_SHORTHAND != 0 {
                    bind_node(s, o, c, ftys[fi], mode_of(fl, mode));
                } else {
                    let sc = s.ast.kid0(c);
                    if sc != NONE {
                        set_child(s, o, sc, ftys[fi], mode);
                        o.eq(s.ty[c as usize], ftys[fi]);
                    }
                }
            }
        }
        o.eq(t, pt);
        return o.done();
    }
    if kd == k::PAT_LIT as u32 {
        let lt = s.ast.lit_ty[g as usize];
        if lt == NONE {
            return o.cpu();
        }
        if lt != 0 {
            o.eq(t, lt);
        }
        o.eq(t, pt);
        return o.done();
    }
    if kd == k::PAT_RANGE as u32 {
        for &c in &kids {
            set_child(s, o, c, pt, mode);
        }
        o.eq(t, pt);
        return o.done();
    }
    if kd == k::PAT_SLICE as u32 {
        let e = match s.kind(pt) {
            tk::SLICE | tk::ARRAY => s.ent(pt)[1],
            tk::INFER => return o.set(WAIT),
            _ => {
                o.mismatch();
                return o.done();
            }
        };
        for &c in &kids {
            let ck = s.ast.kind[c as usize];
            if ck == k::PAT_IDENT as u32
                && s.ast.kid0(c) != NONE
                && s.ast.kind[s.ast.kid0(c) as usize] == k::PAT_REST as u32
            {
                // `rest @ ..` binds a sub-slice (interns `[T]`).
                return o.cpu();
            }
        }
        for &c in &kids {
            if s.ast.kind[c as usize] != k::PAT_REST as u32 {
                set_child(s, o, c, e, mode);
            }
        }
        o.eq(t, pt);
        return o.done();
    }
    o.cpu()
}

/// `relate_seq` over the elements of the list `l`.
fn relate_seq(s: &Snap, o: &mut Out, kids: &[u32], l: u32, rest: Option<usize>, mode: u32) {
    let n = s.tys.list_len(l) as usize;
    let elems: Vec<u32> = (0..n as u32).map(|i| s.tys.elem(l, i)).collect();
    relate_seq_tys(s, o, kids, &elems, rest, mode);
}

/// `relate_seq`: positional sub-patterns against element types, honouring a `..` at index `rest`.
fn relate_seq_tys(s: &Snap, o: &mut Out, kids: &[u32], elems: &[u32], rest: Option<usize>, mode: u32) {
    let n = kids.len();
    for (j, &c) in kids.iter().enumerate() {
        if s.ast.kind[c as usize] == k::PAT_REST as u32 {
            continue;
        }
        let idx = match rest {
            Some(r) if j > r => elems.len().checked_sub(n - j),
            _ => Some(j),
        };
        match idx.and_then(|ix| elems.get(ix)) {
            Some(&e) => set_child(s, o, c, e, mode),
            None => o.mismatch(),
        }
    }
}

#[allow(dead_code)]
const _: u32 = st::COERCE_TO;
