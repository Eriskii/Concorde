//! The item rules the kernel decides, one function per `Chk::fire_*` with the same name and the same order of tests
//! (`shaders/check_rules.metal` mirrors this file function by function). Each decides what the CPU rule would do
//! from the round's snapshot alone: `DONE` or `WAIT` with the side effects recorded in an `Out`, or `CPU` where the
//! CPU rule would intern a type, call the solver, or report. Keep them in step with `fire_*.rs`: the twin test diffs
//! the hybrid checker against `exec::run` on every body.

use super::out::{CPU, DONE, Out, WAIT, adj, st};
use super::rules_pat::fire_pat;
use super::tys::{Fuel, Snap};
use crate::ast::{NONE, k, lit};
use crate::cx::{Pending, pk};
use concorde_ty::consts::{CONST_TAG, tf, tk, ty};

/// Decides item `p` against snapshot `s`.
pub fn fire(s: &Snap, p: &Pending) -> Out {
    fire_with(s, p, &mut Fuel::default())
}

/// As `fire`, counting loop iterations in `f`.
pub fn fire_with(s: &Snap, p: &Pending, f: &mut Fuel) -> Out {
    let mut o = Out::default();
    match p.kind {
        pk::COERCE => fire_coerce(s, p, &mut o, f),
        pk::BLOCK => fire_block(s, p, &mut o, f),
        pk::CAST => fire_cast(s, p, &mut o, f),
        pk::DEREF => fire_deref(s, p, &mut o, f),
        pk::UNOP => fire_unop(s, p, &mut o, f),
        pk::BINOP | pk::ASSIGN_OP => fire_binop(s, p, &mut o, f),
        pk::INDEX => fire_index(s, p, &mut o, f),
        pk::TRY => fire_try(s, p, &mut o, f),
        pk::FIELD | pk::TUPLE_FIELD => fire_field(s, p, &mut o, f),
        pk::PAT => fire_pat(s, p, &mut o, f),
        pk::METHOD => wait_method(s, p, &mut o, f),
        pk::CALL => wait_call(s, p, &mut o, f),
        pk::OBLIG => wait_oblig(s, p, &mut o, f),
        pk::PROJ => wait_proj(s, p, &mut o, f),
        _ => o.cpu(),
    }
    if f.out {
        o.cpu();
    }
    o
}

/// `Chk::block_has_tail`.
fn block_has_tail(s: &Snap, g: u32) -> bool {
    let mut kids = vec![];
    s.ast.kids(g, &mut kids);
    kids.last().is_some_and(|&c| s.ast.kind[c as usize] == k::STMT_EXPR as u32)
}

pub fn fire_coerce(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let from = s.shallow(p.a, f);
    if s.is_infer(from) {
        if s.phase >= 1 {
            o.eq(p.a, p.b);
            return o.done();
        }
        let to = s.shallow(p.b, f);
        let cls = s.ent(from)[2];
        if matches!(cls, 1 | 2) && s.is_unresolved_var(to, f) {
            o.eq(p.a, p.b);
            return o.done();
        }
        if !s.is_infer(to) && matches!(cls, 1 | 2) && !matches!(s.kind(to), tk::REF | tk::REF_MUT | tk::ADT) {
            o.eq(p.a, p.b);
            return o.done();
        }
        if !s.is_infer(to)
            && matches!(
                s.kind(to),
                tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::TUPLE | tk::ARRAY | tk::SLICE | tk::STR
            )
        {
            o.eq(p.a, p.b);
            return o.done();
        }
        return o.set(WAIT);
    }
    o.flag(st::COERCE_TO);
    let to = s.shallow(p.b, f);
    let (fk, tk_) = (s.kind(from), s.kind(to));
    if fk == tk::NEVER {
        // A target still unknown becomes one of rustc's diverging variables (`Chk::diverging`): the CPU records it.
        if s.is_unresolved_var(to, f) {
            return o.cpu();
        }
        if s.ast.kind[p.node as usize] == k::E_BLOCK as u32 && !s.is_infer(to) && block_has_tail(s, p.node) {
            o.flag(st::NEVER_TO);
        }
        o.adj(p.node, adj::NEVER_TO_ANY);
        return o.done();
    }
    if tk_ == tk::INFER {
        // A waiting site waits only when the source could coerce to something else.
        let may_coerce = matches!(fk, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::FN_DEF | tk::CLOSURE)
            || (fk == tk::ADT && s.ent(from)[1] == s.st.boxed);
        if p.c == 1 && s.phase == 0 && may_coerce {
            return o.set(WAIT);
        }
        o.eq(from, to);
        return o.done();
    }
    match (fk, tk_) {
        (tk::REF | tk::REF_MUT, tk::REF | tk::REF_MUT) => {
            let (a, b) = (s.ent(from)[1], s.ent(to)[1]);
            let m = tk_ == tk::REF_MUT;
            let borrow = if m { adj::BORROW_MUT } else { adj::BORROW };
            let (sa, sb) = (s.shallow(a, f), s.shallow(b, f));
            // `&?X` to `&dyn Trait` / `&[T]`: the unsize needs the source type.
            if s.is_infer(sa) && matches!(s.kind(sb), tk::DYN | tk::SLICE) && s.phase == 0 {
                return o.set(WAIT);
            }
            let arr_slice = s.kind(sa) == tk::ARRAY && s.kind(sb) == tk::SLICE;
            if s.heads_compatible(sa, sb) && !arr_slice {
                o.eq(a, b);
                o.adj(p.node, adj::DEREF);
                o.adj(p.node, borrow);
                return o.done();
            }
            if arr_slice {
                o.eq(s.ent(sa)[1], s.ent(sb)[1]);
                o.adj(p.node, adj::DEREF);
                o.adj(p.node, borrow);
                o.adj(p.node, adj::UNSIZE);
                return o.done();
            }
            // `&T` to `&dyn Trait` and deref coercion ask the solver.
            o.cpu()
        }
        (tk::REF | tk::REF_MUT, tk::PTR_CONST | tk::PTR_MUT) | (tk::PTR_MUT, tk::PTR_CONST) => {
            o.eq(s.ent(from)[1], s.ent(to)[1]);
            o.adj(p.node, adj::MUT_TO_CONST);
            o.done()
        }
        (tk::FN_DEF, tk::FN_PTR) | (tk::CLOSURE, tk::FN_PTR) => o.cpu(),
        (tk::ADT, tk::ADT) if is_unsize_adt(s, from, to, f) => {
            let x = s.tys.elem(s.ent(from)[2], 0);
            if s.kind(s.shallow(x, f)) == tk::CLOSURE {
                // `unsize_hint` selects `closure: Unsize<dyn ..>`.
                return o.cpu();
            }
            o.adj(p.node, adj::UNSIZE);
            o.done()
        }
        _ => {
            o.eq(from, to);
            o.done()
        }
    }
}

/// `Chk::is_unsize_adt`: same ADT, first argument a `dyn` on the target side only.
fn is_unsize_adt(s: &Snap, from: u32, to: u32, f: &mut Fuel) -> bool {
    let (ef, et) = (s.ent(from), s.ent(to));
    if ef[0] != tk::ADT || et[0] != tk::ADT || ef[1] != et[1] {
        return false;
    }
    if s.tys.list_len(ef[2]) == 0 || s.tys.list_len(et[2]) == 0 {
        return false;
    }
    let (sx, sy) = (s.shallow(s.tys.elem(ef[2], 0), f), s.shallow(s.tys.elem(et[2], 0), f));
    s.kind(sy) == tk::DYN && s.kind(sx) != tk::DYN
}

pub fn fire_block(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    // A coroutine block's value (`a`) is not the node's type: the CPU rule.
    if p.a != NONE {
        return o.cpu();
    }
    let (mut unknown, mut diverges) = (false, false);
    let mut kids = vec![];
    if !s.ast.kids(p.node, &mut kids) {
        return o.cpu();
    }
    f.iters += kids.len() as u32;
    for &st_ in &kids {
        let kd = s.ast.kind[st_ as usize];
        if kd == k::STMT_SEMI as u32 || kd == k::STMT_EXPR as u32 {
            let e = s.ast.kid0(st_);
            let sh = s.shallow(s.ty[e as usize], f);
            if s.kind(sh) == tk::NEVER {
                diverges = true;
            } else if s.is_infer(sh) {
                unknown = true;
            }
        }
    }
    if unknown && !diverges && s.phase == 0 {
        return o.set(WAIT);
    }
    o.eq(s.ty[p.node as usize], if diverges { ty::NEVER } else { ty::UNIT });
    o.done()
}

pub fn fire_cast(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let mut x = s.ast.kid0(p.node);
    let mut stripped = false;
    for _ in 0..super::flat::FUEL_UP {
        let kd = s.ast.kind[x as usize];
        if kd == k::E_PAREN as u32 || (kd == k::E_UNARY as u32 && s.ast.flags[x as usize] & 3 == k::U_NEG) {
            x = s.ast.kid0(x);
            f.iters += 1;
        } else {
            stripped = true;
            break;
        }
    }
    if !stripped {
        return o.cpu();
    }
    let target = s.shallow(p.a, f);
    if s.ast.kind[x as usize] == k::E_LIT as u32 {
        let sf = s.shallow(s.ty[x as usize], f);
        if s.is_infer(sf) {
            let class = s.ent(sf)[2];
            match (s.ast.lit[x as usize] as u8, s.kind(target)) {
                (lit::INT, tk::INT | tk::UINT) if class == 1 => o.eq(sf, target),
                (lit::FLOAT, tk::FLOAT) if class == 2 => o.eq(sf, target),
                (lit::INT, tk::CHAR) if class == 1 => o.eq(sf, ty::UINT0),
                _ => {}
            }
        }
    }
    o.done()
}

pub fn fire_deref(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let ot = s.ty[s.ast.kid0(p.node) as usize];
    let Some(h) = s.head(ot, f) else { return o.set(WAIT) };
    let e = s.ent(h);
    match e[0] {
        tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => {
            o.eq(s.ty[p.node as usize], e[1]);
            o.done()
        }
        _ => o.cpu(),
    }
}

pub fn fire_unop(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let ot = s.ty[s.ast.kid0(p.node) as usize];
    let t = s.ty[p.node as usize];
    if matches!(s.scalar_kind(ot, f), 1..=4) {
        o.eq(t, ot);
        return o.done();
    }
    if s.head(ot, f).is_none() {
        return o.set(WAIT);
    }
    o.cpu()
}

pub fn fire_binop(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let mut kids = vec![];
    s.ast.kids(p.node, &mut kids);
    let (l, r) = (s.ty[kids[0] as usize], s.ty[kids[1] as usize]);
    let t = s.ty[p.node as usize];
    let op = s.ast.flags[p.node as usize] & k::F_OP_MASK;
    let assign = p.kind == pk::ASSIGN_OP;
    let (sl, sr) = (s.scalar_kind(l, f), s.scalar_kind(r, f));
    let cmp = (k::B_EQ..=k::B_GE).contains(&op);
    let shift = matches!(op, k::B_SHL | k::B_SHR);
    let builtin = sl != 0
        && sr != 0
        && if cmp {
            true
        } else if shift {
            sl == 1 && sr == 1
        } else if matches!(op, k::B_BITAND | k::B_BITOR | k::B_BITXOR) {
            sl == sr && matches!(sl, 1 | 3)
        } else {
            sl == sr && matches!(sl, 1 | 2)
        };
    if builtin {
        if !shift {
            o.eq(l, r);
        }
        if !assign {
            o.eq(t, if cmp { ty::BOOL } else { l });
        }
        return o.done();
    }
    if s.phase < 1 && (s.is_unresolved_var(l, f) || s.is_unresolved_var(r, f)) {
        return o.set(WAIT);
    }
    if s.head(l, f).is_none() {
        if s.phase < 1 {
            return o.set(WAIT);
        }
        o.eq(l, r);
        if !assign {
            o.eq(t, if cmp { ty::BOOL } else { l });
        }
        return o.done();
    }
    // The operator trait path asks the solver.
    o.cpu()
}

pub fn fire_index(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let mut kids = vec![];
    s.ast.kids(p.node, &mut kids);
    let (bt, it) = (s.ty[kids[0] as usize], s.ty[kids[1] as usize]);
    let h = s.shallow(bt, f);
    if s.is_infer(h) {
        return if s.phase < 2 { o.set(WAIT) } else { o.cpu() };
    }
    let is = s.shallow(it, f);
    let idx_class_int = s.is_infer(is) && s.ent(is)[2] == 1;
    // Autoderef step 0 is the base type itself; arrays and slices index builtin.
    let usize_like = s.kind(is) == tk::UINT || idx_class_int;
    if matches!(s.kind(h), tk::ARRAY | tk::SLICE) && usize_like {
        o.eq(it, ty::UINT0 + 5);
        o.eq(s.ty[p.node as usize], s.ent(h)[1]);
        return o.done();
    }
    if s.is_infer(is) && !idx_class_int && s.phase < 1 {
        return o.set(WAIT);
    }
    o.cpu()
}

pub fn fire_try(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let ot = s.ty[s.ast.kid0(p.node) as usize];
    let Some(h) = s.head(ot, f) else { return o.set(WAIT) };
    let e = s.ent(h);
    if e[0] != tk::ADT || (e[1] != s.st.option && e[1] != s.st.result) {
        // `<T as Try>::Output` is a new projection.
        return o.cpu();
    }
    o.eq(s.ty[p.node as usize], s.tys.elem(e[2], 0));
    if e[1] == s.st.result {
        // `closure_ret_of`: the enclosing closure's return variable lives in a CPU map.
        let mut q = s.ast.parent[p.node as usize];
        for _ in 0..super::flat::FUEL_UP {
            if q == NONE {
                break;
            }
            if s.ast.kind[q as usize] == k::E_CLOSURE as u32 {
                return o.cpu();
            }
            q = s.ast.parent[q as usize];
            f.iters += 1;
        }
        if q != NONE {
            return o.cpu();
        }
        let r = s.shallow(s.body_ret[p.body as usize], f);
        let re = s.ent(r);
        if re[0] == tk::ADT && re[1] == s.st.result {
            let ev = s.shallow(s.tys.elem(re[2], 1), f);
            if s.is_infer(ev) {
                o.eq(ev, s.tys.elem(e[2], 1));
            }
        }
    }
    o.done()
}

/// `Tcx::subst` then `norm_aliases` of a field type, when neither interns: no parameters, or exactly one parameter.
pub fn field_ty(s: &Snap, ft: u32, args: u32) -> Option<u32> {
    let mut t = ft;
    if t != 0 && t & CONST_TAG == 0 && s.tys.flags(t) & tf::HAS_PARAM != 0 {
        let e = s.ent(t);
        if e[0] != tk::PARAM {
            return None;
        }
        if args != 0 && e[1] < s.tys.list_len(args) {
            let a = s.tys.elem(args, e[1]);
            if a != concorde_ty::consts::UNSET {
                t = a;
            }
        }
    }
    if t & CONST_TAG != 0 || s.tys.flags(t) & tf::HAS_PROJ != 0 {
        return None;
    }
    Some(t)
}

pub fn fire_field(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let bse = s.ast.kid0(p.node);
    let h = s.shallow(s.ty[bse as usize], f);
    if s.is_infer(h) {
        return if s.phase < 2 { o.set(WAIT) } else { o.cpu() };
    }
    let tuple = p.kind == pk::TUPLE_FIELD;
    let idx = s.ast.litval[p.node as usize];
    let name = s.ast.payload[p.node as usize];
    // Autoderef through builtin steps only (`&`, `&mut`, `Box`); an overloaded `Deref` asks the solver.
    let mut cur = h;
    for si in 0..=10u32 {
        let e = s.ent(cur);
        f.iters += 1 + s.st.fields(if e[0] == tk::ADT { e[1] } else { u32::MAX }).len() as u32;
        let mut ft = None;
        if e[0] == tk::TUPLE && tuple {
            if idx < s.tys.list_len(e[1]) {
                ft = Some(s.tys.elem(e[1], idx));
            }
        } else if e[0] == tk::ADT {
            let fields = s.st.fields(e[1]);
            let fd = if tuple {
                fields.get(idx as usize).copied()
            } else {
                fields.iter().copied().find(|&x| s.st.def_name[x as usize] == name)
            };
            if let Some(fd) = fd {
                match field_ty(s, s.st.ty_of[fd as usize], e[2]) {
                    Some(t) => ft = Some(t),
                    None => return o.cpu(),
                }
            }
        }
        if let Some(ft) = ft {
            for _ in 0..si {
                o.adj(bse, adj::DEREF);
            }
            o.eq(s.ty[p.node as usize], ft);
            return o.done();
        }
        if si == 10 {
            break;
        }
        let next = match e[0] {
            tk::REF | tk::REF_MUT => e[1],
            tk::ADT if e[1] == s.st.boxed => {
                if s.tys.list_len(e[2]) == 0 {
                    break;
                }
                s.tys.elem(e[2], 0)
            }
            tk::ADT => return o.cpu(),
            _ => break,
        };
        cur = s.shallow(next, f);
        if s.is_infer(cur) {
            break;
        }
    }
    if s.phase >= 2 {
        return o.cpu();
    }
    o.set(WAIT)
}

pub fn wait_method(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let recv = s.ast.kid0(p.node);
    if s.is_infer(s.shallow(s.ty[recv as usize], f)) && s.phase == 0 {
        return o.set(WAIT);
    }
    o.cpu()
}

pub fn wait_call(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let callee = s.ast.kid0(p.node);
    if s.head(s.ty[callee as usize], f).is_none() {
        return o.set(WAIT);
    }
    o.cpu()
}

pub fn wait_oblig(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    if s.is_unresolved_var(s.tys.elem(p.b, 0), f) {
        return o.set(WAIT);
    }
    o.cpu()
}

pub fn wait_proj(s: &Snap, p: &Pending, o: &mut Out, f: &mut Fuel) {
    let e = s.ent(p.a);
    if s.head(s.tys.elem(e[2], 0), f).is_none() {
        return o.set(WAIT);
    }
    o.cpu()
}

#[allow(dead_code)]
const _: (u32, u32) = (DONE, CPU);
