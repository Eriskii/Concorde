//! Paths, generic arguments, associated type bindings and const arguments. The type forms are in `type_forms.rs`.

use super::G;
use crate::ast as k;
use crate::classes as c;
use crate::isa::*;
use crate::program::{Asm, Rule};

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
pub(super) fn qpath(a: &mut Asm, g: &G, kind: u16, seg: Rule) {
    qpath_with(a, g, kind, g.r.path_seg_ty, seg);
}

/// `<T as Trait<..>>::rest`: trait segments are type-style paths, the segments after `>::` use `seg`.
pub(super) fn qpath_with(a: &mut Asm, g: &G, kind: u16, trait_seg: Rule, seg: Rule) {
    qpath_tail(a, g, kind, trait_seg, seg, false);
}

/// `qpath_with`; with `open_tail` the segments after `>` may be missing, and a `::` not followed by a segment is left
/// for the caller (fn delegation: `reuse <F as Trait>::*`, `reuse <F as Trait>::{a, b}`).
pub(super) fn qpath_tail(a: &mut Asm, g: &G, kind: u16, trait_seg: Rule, seg: Rule, open_tail: bool) {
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
        segs_loop(a, g, trait_seg, true);
    });
    a.exp(s.gt);
    a.paycnt();
    if open_tail {
        a.when((s.cc, s.pathseg), |a| {
            a.adv();
            segs_loop(a, g, seg, false);
        });
    } else {
        a.exp(s.cc);
        segs_loop(a, g, seg, false);
    }
    a.close();
}

pub fn define(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;
    let lt_lparen = a.s(&[c::LT, c::LPAREN]);

    // path_seg_ty: segment of a type path; generic args `<..>`, `::<..>` and `Fn(..) -> ..` sugar allowed.
    a.def(r.path_seg_ty, "path_seg_ty");
    let (full, angle, turbo, paren, done) = (a.label(), a.label(), a.label(), a.label(), a.label());
    let plain_seg = a.label();
    a.if_((s.pathseg, s.lt, s.eq), plain_seg);
    a.if_((s.pathseg, lt_lparen), full);
    a.if_((s.pathseg, s.cc, lt_lparen), full);
    a.bind(plain_seg);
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
    a.switch(&[(&[c::LPAREN], paren)], angle);
    a.bind(angle);
    a.flag(k::F_ANGLE);
    a.call(r.generic_args);
    a.jmp(done);
    a.bind(paren);
    a.flag(k::F_PAREN_ARGS);
    // `method(..)`: return-type notation, no children.
    let (rtn, args) = (a.label(), a.label());
    let (dotdot, rparen) = (a.s(&[c::DOTDOT]), a.s(&[c::RPAREN]));
    a.if_((s.lparen, dotdot, rparen), rtn);
    a.jmp(args);
    a.bind(rtn);
    a.flag(k::F_RTN);
    a.skipg();
    a.jmp(done);
    a.bind(args);
    let (ty, ty_no_plus) = (r.ty, r.ty_no_plus);
    a.comma_group(s.eof, s.comma, |a| a.call(ty));
    a.when(s.arrow, |a| {
        a.flag(k::F_HAS_RET);
        a.adv();
        a.call(ty_no_plus);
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
    a.ifx(Look::Assoc, 0, false, assoc);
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
    // `method(..): Bounds` (return-type notation).
    a.when(s.lparen, |a| {
        a.flag(k::F_ASSOC_RTN);
        a.skipg();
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
    let inline = a.label();
    a.ifx(Look::Inline, 0, false, inline);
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
    // Inline (inside a body): the argument is parsed. Called with the `CONST_ARG` node open.
    a.bind(inline);
    a.call(r.const_arg_inline);
    a.jmp(done);
    a.def(r.const_arg_inline, "const_arg_inline");
    let (iblk, ineg, ilit, ipath, idone) = (a.label(), a.label(), a.label(), a.label(), a.label());
    a.switch(&[(&[c::LBRACE], iblk), (&[c::MINUS], ineg), (&lit_cls, ilit), (&pathseg_cls, ipath)], idone);
    a.bind(iblk);
    a.call(r.block_expr);
    a.ret();
    a.bind(ineg);
    a.open(k::E_UNARY);
    a.flag(k::U_NEG);
    a.adv();
    a.leafpos(k::E_LIT);
    a.close();
    a.ret();
    a.bind(ilit);
    a.leafpos(k::E_LIT);
    a.ret();
    a.bind(ipath);
    a.call(r.path_expr);
    a.bind(idone);
    a.ret();

    super::type_forms::define(a, g);
}
