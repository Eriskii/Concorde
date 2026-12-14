//! The `ty` rule and the type forms it dispatches to: references, pointers, slices and arrays, tuples, `fn` types,
//! `dyn`/`impl`, qualified paths, macros. Paths, generic arguments and const arguments are in `types.rs`.

use super::G;
use super::types::qpath_with;
use crate::ast as k;
use crate::classes as c;
use crate::isa::*;
use crate::program::{Asm, Label};

fn ty_tuple(a: &mut Asm, g: &G) {
    let s = &g.s;
    a.open(k::TY_TUPLE);
    a.enter();
    let (end, tuple, paren) = (a.label(), a.label(), a.label());
    a.if_(s.eof, end);
    a.call(g.r.ty);
    a.if_(s.comma, tuple);
    a.jmp(paren);
    a.bind(tuple);
    a.adv();
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    a.if_(s.eof, done);
    a.call(g.r.ty);
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.jmp(end);
    a.bind(paren);
    a.setk(k::TY_PAREN);
    a.bind(end);
    a.exit();
    a.close();
}

fn ty_array(a: &mut Asm, g: &G) {
    let s = &g.s;
    a.open(k::TY_ARRAY);
    a.enter();
    a.call(g.r.ty);
    let (slice, done) = (a.label(), a.label());
    a.ifn(s.semi, slice);
    a.adv();
    a.open(k::ARRAY_LEN);
    let (inl, len_done) = (a.label(), a.label());
    a.ifx(Look::Inline, 0, false, inl);
    a.skipx(0, false);
    a.jmp(len_done);
    a.bind(inl);
    a.callx(g.r.expr, 0, super::exprs::CTX_ALL);
    a.bind(len_done);
    a.close();
    a.jmp(done);
    a.bind(slice);
    a.setk(k::TY_SLICE);
    a.bind(done);
    a.exit();
    a.close();
}

fn ty_fn(a: &mut Asm, g: &G) {
    let s = &g.s;
    a.open(k::TY_FN);
    a.when(s.kw_for, |a| a.call(g.r.binder));
    let kw_unsafe = a.s(&[c::KW_UNSAFE]);
    a.when(kw_unsafe, |a| {
        a.flag(k::F_UNSAFE);
        a.adv();
    });
    let kw_extern = a.s(&[c::KW_EXTERN]);
    a.when(kw_extern, |a| {
        a.flag(k::F_EXTERN);
        a.call(g.r.abi);
    });
    let kw_fn = a.s(&[c::KW_FN]);
    a.exp(kw_fn);
    let mut names = crate::program::ident_like_classes();
    names.push(c::UNDERSCORE);
    let name_colon = a.s(&names);
    let ellipsis = a.s(&[c::ELLIPSIS]);
    a.comma_group(s.eof, s.comma, |a| {
        a.when(s.attr_start, |a| a.call(g.r.attrs));
        a.when((name_colon, s.colon), |a| {
            a.adv();
            a.adv();
        });
        a.when_else(
            ellipsis,
            |a| {
                a.flag(k::F_VARIADIC);
                a.adv();
            },
            |a| a.call(g.r.ty),
        );
    });
    a.when(s.arrow, |a| {
        a.flag(k::F_HAS_RET);
        a.adv();
        a.call(g.r.ty_no_plus);
    });
    a.close();
}

pub fn define(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;
    let ls: Vec<Label> = (0..16).map(|_| a.label()).collect();
    let [paren, brack, refl, ptr, never, infer, fnl, forl, dynl, impll, qpath_l, typeof_l, path, err, ..] = ls[..]
    else {
        unreachable!()
    };
    let path_cls: Vec<u8> = crate::program::path_segment_classes().into_iter().chain([c::COLONCOLON]).collect();
    let (dyn15, bound15) = (a.s(&[c::DYN_2015]), a.s(&crate::program::dyn_2015_bound_classes()));
    let open_delim = a.s(&[c::LPAREN, c::LBRACK, c::LBRACE]);
    let macro_l = a.label();

    // `ty`: full type position, where a bare trait object `Path + Bound (+ Bound)*` is unambiguous (e.g. generic args
    // `Box<Any + 'static>`, `Box<error::Error + Send + Sync>`, type aliases, parens). Non-path types dispatch straight
    // to `ty_no_plus`.
    a.def(r.ty, "ty");
    let (path_plus, dyn15_plus, try_fast, check_cc_plus, full_plus, macro_check_plus, plain_plus, plus_after) =
        (a.label(), a.label(), a.label(), a.label(), a.label(), a.label(), a.label(), a.label());
    a.switch(&[(&path_cls, path_plus), (&[c::DYN_2015], dyn15_plus)], r.ty_no_plus);
    a.bind(dyn15_plus);
    a.if_((dyn15, bound15), dynl);
    a.bind(path_plus);
    a.if_((s.pathseg, s.plus), full_plus);
    a.if_((s.pathseg, s.cc), check_cc_plus);
    a.if_(s.cc, check_cc_plus);
    a.jmp(try_fast);
    a.bind(check_cc_plus);
    a.ifx(Look::AfterPath, s.plus, false, full_plus);
    a.bind(try_fast);
    a.path(k::TY_PATH, 1, full_plus);
    a.ret();
    a.bind(full_plus);
    a.if_((s.pathseg, s.bang, open_delim), macro_l);
    a.if_((s.pathseg, s.cc), macro_check_plus);
    a.if_(s.cc, macro_check_plus);
    a.bind(plain_plus);
    a.open(k::TY_PATH);
    a.call(r.path_segs_ty);
    a.if_(s.plus, plus_after);
    a.close();
    a.ret();
    a.bind(plus_after);
    // Re-tag the open path as the first `TRAIT_BOUND` and wrap it in a bare `TY_DYN`, then parse the remaining bounds.
    a.setk(k::TRAIT_BOUND);
    a.close();
    a.wrap(k::TY_DYN);
    a.flag(k::F_BARE);
    a.adv();
    a.call(r.bounds);
    a.close();
    a.ret();
    a.bind(macro_check_plus);
    a.ifx(Look::MacroPath, 0, true, plain_plus);
    a.jmp(macro_l);

    // `ty_no_plus`: type position where a trailing `+` belongs to an enclosing construct (`x as T + 1`, `&T`, `*const T`,
    // `fn() -> T`, `Fn() -> T + Send`).
    a.def(r.ty_no_plus, "ty");
    a.switch(
        &[
            (&[c::LPAREN], paren),
            (&[c::LBRACK], brack),
            (&[c::AMP], refl),
            (&[c::STAR], ptr),
            (&[c::BANG], never),
            (&[c::UNDERSCORE], infer),
            (&[c::KW_FN, c::KW_UNSAFE, c::KW_EXTERN], fnl),
            (&[c::KW_FOR], forl),
            (&[c::KW_DYN], dynl),
            (&[c::KW_IMPL], impll),
            (&[c::LT], qpath_l),
            (&[c::KW_TYPEOF], typeof_l),
            (&path_cls, path),
            (&[c::DYN_2015], ls[15]),
        ],
        err,
    );
    // `dyn` in 2015: a trait object when a bound follows, else a path segment.
    a.bind(ls[15]);
    a.if_((dyn15, bound15), dynl);
    a.jmp(path);
    a.bind(paren);
    ty_tuple(a, g);
    a.ret();
    a.bind(brack);
    ty_array(a, g);
    a.ret();
    a.bind(refl);
    a.open(k::TY_REF);
    a.adv();
    a.when(s.lifetime, |a| a.leaf(k::LIFETIME));
    // `&pin mut T` / `&pin const T` (pin_ergonomics): `Pin<&mut T>` / `Pin<&T>`.
    let (pin_s, mut_const) = (a.s(&[c::PIN]), a.s(&[c::KW_MUT, c::KW_CONST]));
    a.when((pin_s, mut_const), |a| {
        a.flag(k::F_TY_PIN);
        a.adv();
        a.when(s.kw_const, |a| a.adv());
    });
    a.when(s.kw_mut, |a| {
        a.flag(k::F_PTR_MUT);
        a.adv();
    });
    a.call(r.ty_no_plus);
    a.close();
    a.ret();
    a.bind(ptr);
    a.open(k::TY_PTR);
    a.adv();
    let (is_const, is_mut, ok) = (a.label(), a.label(), a.label());
    a.switch(&[(&[c::KW_CONST], is_const), (&[c::KW_MUT], is_mut)], err);
    a.bind(is_const);
    a.flag(k::F_PTR_CONST);
    a.jmp(ok);
    a.bind(is_mut);
    a.flag(k::F_PTR_MUT);
    a.bind(ok);
    a.adv();
    a.call(r.ty_no_plus);
    a.close();
    a.ret();
    a.bind(never);
    a.leaf(k::TY_NEVER);
    a.ret();
    a.bind(infer);
    a.leaf(k::TY_INFER);
    a.ret();
    a.bind(fnl);
    ty_fn(a, g);
    a.ret();
    a.bind(forl);
    let fn_start = s.fn_start;
    a.ifx(Look::AfterFor, fn_start, false, fnl);
    a.open(k::TY_DYN);
    a.flag(k::F_BARE);
    a.call(r.bounds);
    a.close();
    a.ret();
    a.bind(dynl);
    a.open(k::TY_DYN);
    a.adv();
    a.call(r.bounds);
    a.close();
    a.ret();
    a.bind(impll);
    a.open(k::TY_IMPL);
    a.adv();
    a.call(r.bounds);
    a.close();
    a.ret();
    a.bind(qpath_l);
    qpath_with(a, g, k::TY_PATH, r.path_seg_ty, r.path_seg_ty);
    a.ret();
    a.bind(typeof_l);
    a.open(k::TY_TYPEOF);
    a.adv();
    a.enter();
    a.toend();
    a.exit();
    a.close();
    a.ret();
    a.bind(path);
    let full = a.label();
    a.path(k::TY_PATH, 1, full);
    a.ret();
    a.bind(full);
    a.if_((s.pathseg, s.bang, open_delim), macro_l);
    a.if_((s.pathseg, s.cc), ls[14]);
    a.if_(s.cc, ls[14]);
    let plain = a.label();
    a.bind(plain);
    a.open(k::TY_PATH);
    a.call(r.path_segs_ty);
    a.close();
    a.ret();
    a.bind(ls[14]);
    a.ifx(Look::MacroPath, 0, true, plain);
    a.bind(macro_l);
    a.open(k::TY_MACRO);
    a.call(r.path_segs_mod);
    a.exp(s.bang);
    a.open(k::DELIM);
    a.skipg();
    a.close();
    a.close();
    a.ret();
    a.bind(err);
    a.err();
}
