//! Paths, generic arguments, types, bounds, generic parameters and where clauses.

use super::G;
use crate::ast as k;
use crate::classes as c;
use crate::isa::*;
use crate::program::{Asm, Label, Rule};

/// `seg (:: seg)*` as consecutive sibling nodes, optionally counting segments in the node frame.
fn segs_loop(a: &mut Asm, g: &G, seg: Rule, count: bool) {
    let (top, more, done) = (a.label(), a.label(), a.label());
    a.bind(top);
    a.call(seg);
    if count {
        a.cntinc();
    }
    a.if_((g.s.cc, g.s.pathseg), more);
    a.jmp(done);
    a.bind(more);
    a.adv();
    a.jmp(top);
    a.bind(done);
}

/// `<T as Trait>::A::B` / `<T>::A` as a node of `kind`.
fn qpath(a: &mut Asm, g: &G, kind: u16, seg: Rule) {
    let s = &g.s;
    a.open(kind);
    a.flag(k::F_QSELF);
    a.adv();
    a.call(g.r.ty);
    a.when(s.kw_as, |a| {
        a.adv();
        a.when(s.cc, |a| {
            a.flag(k::F_GLOBAL);
            a.adv();
        });
        segs_loop(a, g, seg, true);
    });
    a.exp(s.gt);
    a.paycnt();
    a.exp(s.cc);
    segs_loop(a, g, seg, false);
    a.close();
}

pub fn define(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;
    let lt_lparen = a.s(&[c::LT, c::LPAREN]);

    // path_seg_ty: segment of a type path; generic args `<..>`, `::<..>` and `Fn(..) -> ..` sugar allowed.
    a.def(r.path_seg_ty, "path_seg_ty");
    let (full, angle, turbo, paren, done) = (a.label(), a.label(), a.label(), a.label(), a.label());
    a.if_((s.pathseg, lt_lparen), full);
    a.if_((s.pathseg, s.cc, s.lt), full);
    a.leaf(k::PATH_SEG);
    a.ret();
    a.bind(full);
    a.open(k::PATH_SEG);
    a.paytok();
    a.adv();
    a.switch(&[(&[c::COLONCOLON], turbo), (&[c::LT], angle), (&[c::LPAREN], paren)], done);
    a.bind(turbo);
    a.flag(k::F_TURBOFISH);
    a.adv();
    a.bind(angle);
    a.flag(k::F_ANGLE);
    a.call(r.generic_args);
    a.jmp(done);
    a.bind(paren);
    a.flag(k::F_PAREN_ARGS);
    let ty = r.ty;
    a.comma_group(s.eof, s.comma, |a| a.call(ty));
    a.when(s.arrow, |a| {
        a.flag(k::F_HAS_RET);
        a.adv();
        a.call(ty);
    });
    a.bind(done);
    a.close();
    a.ret();

    // path_seg_mod: segment of a path in expression/pattern/macro position: only turbofish arguments.
    a.def(r.path_seg_mod, "path_seg_mod");
    let (full, done) = (a.label(), a.label());
    a.if_((s.pathseg, s.cc, s.lt), full);
    a.leaf(k::PATH_SEG);
    a.ret();
    a.bind(full);
    a.open(k::PATH_SEG);
    a.paytok();
    a.adv();
    a.flag(k::F_TURBOFISH | k::F_ANGLE);
    a.adv();
    a.call(r.generic_args);
    a.bind(done);
    a.close();
    a.ret();

    for (rule, seg, name) in
        [(r.path_segs_ty, r.path_seg_ty, "path_segs_ty"), (r.path_segs_mod, r.path_seg_mod, "path_segs_mod")]
    {
        a.def(rule, name);
        a.when(s.cc, |a| {
            a.flag(k::F_GLOBAL);
            a.adv();
        });
        segs_loop(a, g, seg, false);
        a.ret();
    }

    // generic_args: at `<`.
    a.def(r.generic_args, "generic_args");
    a.adv();
    let (top, next, done) = (a.label(), a.label(), a.label());
    let (l_life, l_const, l_ident, l_type) = (a.label(), a.label(), a.label(), a.label());
    let ident_cls = crate::program::ident_like_classes();
    let const_cls: Vec<u8> =
        (c::LIT_INT..=c::LIT_OTHER).chain([c::MINUS, c::LBRACE, c::KW_TRUE, c::KW_FALSE]).collect();
    a.bind(top);
    a.if_(s.gt, done);
    a.switch(&[(&[c::LIFETIME], l_life), (&const_cls, l_const), (&ident_cls, l_ident)], l_type);
    a.bind(l_life);
    a.leaf(k::LIFETIME);
    a.jmp(next);
    a.bind(l_const);
    a.call(r.const_arg);
    a.jmp(next);
    a.bind(l_ident);
    let assoc = a.label();
    a.ifx(X_ASSOC, 0, false, assoc);
    a.bind(l_type);
    a.call(r.ty);
    a.jmp(next);
    a.bind(assoc);
    a.call(r.assoc_binding);
    a.bind(next);
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.exp(s.gt);
    a.ret();

    // assoc_binding: `Name<args>? = Ty` or `Name<args>?: Bounds`.
    a.def(r.assoc_binding, "assoc_binding");
    a.open(k::ASSOC_BINDING);
    a.paytok();
    a.adv();
    a.when(s.lt, |a| {
        a.flag(k::F_HAS_ARGS);
        a.open(k::GENERIC_ARGS);
        a.call(r.generic_args);
        a.close();
    });
    let (eq_l, colon_l, done, ty_l) = (a.label(), a.label(), a.label(), a.label());
    a.switch(&[(&[c::EQ], eq_l), (&[c::COLON], colon_l)], done);
    a.bind(eq_l);
    a.adv();
    a.ifn(s.const_arg_start, ty_l);
    a.call(r.const_arg);
    a.jmp(done);
    a.bind(ty_l);
    a.call(r.ty);
    a.jmp(done);
    a.bind(colon_l);
    a.flag(k::F_ASSOC_BOUND);
    a.adv();
    a.call(r.bounds);
    a.bind(done);
    a.close();
    a.ret();

    // const_arg: a literal, `-literal`, block or (const parameter defaults) a path, as an opaque leaf.
    a.def(r.const_arg, "const_arg");
    a.open(k::CONST_ARG);
    let (blk, neg, lit, path, done) = (a.label(), a.label(), a.label(), a.label(), a.label());
    let lit_cls: Vec<u8> = (c::LIT_INT..=c::LIT_OTHER).chain([c::KW_TRUE, c::KW_FALSE]).collect();
    let pathseg_cls = crate::program::path_segment_classes();
    a.switch(&[(&[c::LBRACE], blk), (&[c::MINUS], neg), (&lit_cls, lit), (&pathseg_cls, path)], done);
    a.bind(blk);
    a.skipg();
    a.jmp(done);
    a.bind(neg);
    a.adv();
    a.bind(lit);
    a.adv();
    a.jmp(done);
    a.bind(path);
    a.adv();
    a.while_((s.cc, s.pathseg), |a| {
        a.adv();
        a.adv();
    });
    a.bind(done);
    a.close();
    a.ret();

    define_types(a, g);
}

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
    a.skipx(0, false);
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
    let name_colon = a.s(&[
        c::UNDERSCORE,
        c::IDENT,
        c::MACRO_RULES,
        c::RAW,
        c::SAFE,
        c::UNION,
        c::AUTO,
        c::DEFAULT,
        c::BUILTIN,
        c::KW_GEN,
    ]);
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
        a.call(g.r.ty);
    });
    a.close();
}

fn define_types(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;
    a.def(r.ty, "ty");
    let ls: Vec<Label> = (0..16).map(|_| a.label()).collect();
    let [paren, brack, refl, ptr, never, infer, fnl, forl, dynl, impll, qpath_l, typeof_l, path, err, ..] = ls[..]
    else {
        unreachable!()
    };
    let path_cls: Vec<u8> = crate::program::path_segment_classes().into_iter().chain([c::COLONCOLON]).collect();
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
        ],
        err,
    );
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
    a.when(s.kw_mut, |a| {
        a.flag(k::F_PTR_MUT);
        a.adv();
    });
    a.call(r.ty);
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
    a.call(r.ty);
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
    a.ifx(X_AFTER_FOR, fn_start, false, fnl);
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
    qpath(a, g, k::TY_PATH, r.path_seg_ty);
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
    let (macro_l, maybe_macro, full) = (a.label(), a.label(), a.label());
    a.if_((s.pathseg, s.simple_follow), maybe_macro);
    a.jmp(full);
    a.bind(maybe_macro);
    a.open(k::TY_PATH);
    a.leaf(k::PATH_SEG);
    a.close();
    a.ret();
    a.bind(full);
    a.if_((s.pathseg, s.bang), macro_l);
    a.if_((s.pathseg, s.cc), ls[14]);
    a.if_(s.cc, ls[14]);
    let plain = a.label();
    a.bind(plain);
    a.open(k::TY_PATH);
    a.call(r.path_segs_ty);
    a.close();
    a.ret();
    a.bind(ls[14]);
    a.ifx(X_AFTER_PATH, s.bang_only, true, plain);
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
