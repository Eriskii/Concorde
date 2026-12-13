//! Patterns and function parameters.

use super::G;
use super::pat_parts::{bound_start, emit_field_pat, emit_ident_binding, emit_lit_pat, emit_range};
use crate::ast as k;
use crate::classes as c;
use crate::isa::*;
use crate::program::{Asm, ident_like_classes, path_segment_classes};

pub fn define(a: &mut Asm, g: &G) {
    define_params(a, g);
    define_pats(a, g);
}

fn define_params(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;

    // params: the `(..)` list of a function.
    a.def(r.params, "params");
    a.open(k::PARAMS);
    a.comma_group(s.eof, s.comma, |a| a.call(r.param));
    a.close();
    a.ret();

    a.def(r.param, "param");
    a.open(k::PARAM);
    a.when(s.attr_start, |a| a.call(r.attrs));
    let (self_l, plain, done, var) = (a.label(), a.label(), a.label(), a.label());
    a.ifx(Look::SelfParam, 0, false, self_l);
    let ellipsis = a.s(&[c::ELLIPSIS]);
    a.if_(ellipsis, var);
    a.jmp(plain);
    a.bind(var);
    a.flag(k::F_VARIADIC);
    a.adv();
    a.jmp(done);
    a.bind(self_l);
    a.setk(k::SELF_PARAM);
    let (pin_s, mut_const) = (a.s(&[c::PIN]), a.s(&[c::KW_MUT, c::KW_CONST]));
    a.when(s.amp, |a| {
        a.flag(k::F_REF);
        a.adv();
        a.when(s.lifetime, |a| a.leaf(k::LIFETIME));
        // `&pin mut self` / `&pin const self` (pin_ergonomics).
        a.when((pin_s, mut_const), |a| {
            a.flag(k::F_SELF_PIN);
            a.adv();
            a.when(s.kw_const, |a| a.adv());
        });
    });
    a.when(s.kw_mut, |a| {
        a.flag(k::F_SELF_MUT);
        a.adv();
    });
    let kw_self = a.s(&[c::KW_SELF_LOWER]);
    a.exp(kw_self);
    a.when(s.colon, |a| {
        a.flag(k::F_TYPED);
        a.adv();
        a.call(r.ty);
    });
    a.jmp(done);
    a.bind(plain);
    a.call(r.pat_single);
    a.exp(s.colon);
    a.when_else(
        ellipsis,
        |a| {
            a.flag(k::F_VARIADIC);
            a.adv();
        },
        |a| a.call(r.ty),
    );
    a.bind(done);
    a.close();
    a.ret();
}

fn define_pats(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;
    let pipe_or_end = a.s(&[c::PIPE]);

    // pat: or-patterns allowed (nested position).
    a.def(r.pat, "pat");
    let (alt, single) = (a.label(), a.label());
    a.ifx(Look::Pipe, 0, false, alt);
    a.bind(single);
    a.call(r.pat_single);
    a.ret();
    a.bind(alt);
    a.open(k::PAT_OR);
    a.when(pipe_or_end, |a| a.adv());
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    a.call(r.pat_single);
    a.ifn(pipe_or_end, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.close();
    a.ret();

    // pat_path: a (possibly qualified) path used as a pattern.
    a.def(r.pat_path, "pat_path");
    let (q, plain) = (a.label(), a.label());
    a.if_(s.lt, q);
    a.bind(plain);
    a.open(k::PAT_PATH);
    a.call(r.path_segs_mod);
    a.close();
    a.ret();
    a.bind(q);
    a.open(k::PAT_PATH);
    a.flag(k::F_QSELF);
    a.adv();
    a.call(r.ty);
    a.when(s.kw_as, |a| {
        a.adv();
        a.when(s.cc, |a| {
            a.flag(k::F_GLOBAL);
            a.adv();
        });
        let (top, more, done) = (a.label(), a.label(), a.label());
        a.bind(top);
        a.call(r.path_seg_ty);
        a.cntinc();
        a.if_((s.cc, s.pathseg), more);
        a.jmp(done);
        a.bind(more);
        a.adv();
        a.jmp(top);
        a.bind(done);
    });
    a.exp(s.gt);
    a.paycnt();
    a.exp(s.cc);
    let (top, more, done) = (a.label(), a.label(), a.label());
    a.bind(top);
    a.call(r.path_seg_mod);
    a.if_((s.cc, s.pathseg), more);
    a.jmp(done);
    a.bind(more);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.close();
    a.ret();

    // pat_single
    a.def(r.pat_single, "pat_single");
    let ls: Vec<_> = (0..16).map(|_| a.label()).collect();
    let [wild, refp, tuple, slice, ident_kw, boxp, dotdot, dotdoteq, litp, constp, pathp, truefalse, err, ..] = ls[..]
    else {
        unreachable!()
    };
    let ident_cls = ident_like_classes();
    let pathish: Vec<u8> = path_segment_classes().into_iter().chain([c::COLONCOLON, c::LT]).collect();
    let lit_cls: Vec<u8> = (c::LIT_INT..=c::LIT_OTHER).chain([c::MINUS]).collect();
    let _ = &ident_cls;
    a.switch(
        &[
            (&[c::UNDERSCORE], wild),
            (&[c::AMP], refp),
            (&[c::LPAREN], tuple),
            (&[c::LBRACK], slice),
            (&[c::KW_REF, c::KW_MUT], ident_kw),
            (&[c::KW_BOX], boxp),
            (&[c::DOTDOT], dotdot),
            (&[c::DOTDOTEQ], dotdoteq),
            (&lit_cls, litp),
            (&[c::KW_CONST], constp),
            (&[c::KW_TRUE, c::KW_FALSE], truefalse),
            (&pathish, pathp),
        ],
        err,
    );
    a.bind(wild);
    a.leaf(k::PAT_WILD);
    a.ret();
    a.bind(refp);
    a.open(k::PAT_REF);
    a.adv();
    a.when(s.kw_mut, |a| {
        a.flag(k::F_PAT_MUT);
        a.adv();
    });
    a.call(r.pat_single);
    a.close();
    a.ret();
    // tuple or parenthesized
    a.bind(tuple);
    a.open(k::PAT_TUPLE);
    a.enter();
    let (end, tup, paren) = (a.label(), a.label(), a.label());
    a.if_(s.eof, end);
    a.call(r.pat);
    a.if_(s.comma, tup);
    a.jmp(paren);
    a.bind(tup);
    a.adv();
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    a.if_(s.eof, done);
    a.call(r.pat);
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.jmp(end);
    a.bind(paren);
    a.setk(k::PAT_PAREN);
    a.bind(end);
    a.exit();
    a.close();
    a.ret();
    a.bind(slice);
    a.open(k::PAT_SLICE);
    a.comma_group(s.eof, s.comma, |a| a.call(r.pat));
    a.close();
    a.ret();
    // ref / mut binding
    a.bind(ident_kw);
    emit_ident_binding(a, g);
    a.ret();
    a.bind(boxp);
    a.open(k::PAT_BOX);
    a.adv();
    a.call(r.pat_single);
    a.close();
    a.ret();
    // `..` rest or `..hi` range
    a.bind(dotdot);
    let bs = a.s(&bound_start());
    let range_l = a.label();
    let dd_only = a.s(&[c::DOTDOT]);
    a.if_((dd_only, bs), range_l);
    a.leaf(k::PAT_REST);
    a.ret();
    a.bind(dotdoteq);
    a.bind(range_l);
    emit_range(a, g);
    a.ret();
    // literal (with optional `-`), possibly a range start
    a.bind(litp);
    let lit_leaf = a.label();
    a.ifx(Look::Range, 0, true, lit_leaf);
    emit_range(a, g);
    a.ret();
    a.bind(lit_leaf);
    emit_lit_pat(a, g);
    a.ret();
    a.bind(truefalse);
    a.leaf(k::PAT_LIT);
    a.ret();
    a.bind(constp);
    a.open(k::PAT_CONST);
    a.adv();
    let (cinl, cdone) = (a.label(), a.label());
    a.ifx(Look::Inline, 0, false, cinl);
    a.skipg();
    a.jmp(cdone);
    a.bind(cinl);
    a.call(r.block_expr);
    a.bind(cdone);
    a.close();
    a.ret();
    // path based patterns
    a.bind(pathp);
    let (quick, macro_l, tstruct, sstruct, range2) = (a.label(), a.label(), a.label(), a.label(), a.label());
    let (builtin_s, derefp) = (a.s(&[c::BUILTIN]), a.label());
    a.if_((builtin_s, s.hash), derefp);
    let quick_follow = a.s(&[c::COLON, c::COMMA, c::AT, c::EOF, c::PIPE, c::EQ, c::RPAREN, c::RBRACK, c::KW_IF]);
    a.if_((s.ident, quick_follow), quick);
    a.ifx(Look::AfterPath, s.bang_only, false, macro_l);
    a.ifx(Look::AfterPath, s.lparen_only, false, tstruct);
    a.ifx(Look::AfterPath, s.lbrace_only, false, sstruct);
    a.ifx(Look::Range, 0, false, range2);
    // `ident::..` is a path; a lone identifier is a binding; `self`, `Self`, `crate`, `::` and `<` start paths.
    let path_l = a.label();
    let not_single = a.s(&[c::COLONCOLON, c::LT]);
    a.if_((s.ident, not_single), path_l);
    a.if_(s.ident, quick);
    a.bind(path_l);
    a.call(r.pat_path);
    a.ret();
    a.bind(quick);
    emit_ident_binding(a, g);
    a.ret();
    a.bind(macro_l);
    a.open(k::PAT_MACRO);
    a.call(r.path_segs_mod);
    a.exp(s.bang);
    a.open(k::DELIM);
    a.skipg();
    a.close();
    a.close();
    a.ret();
    a.bind(tstruct);
    a.open(k::PAT_TUPLE_STRUCT);
    a.call(r.pat_path);
    a.comma_group(s.eof, s.comma, |a| a.call(r.pat));
    a.close();
    a.ret();
    a.bind(sstruct);
    a.open(k::PAT_STRUCT);
    a.call(r.pat_path);
    a.enter();
    let (top, done) = (a.label(), a.label());
    let dd = a.s(&[c::DOTDOT]);
    a.bind(top);
    a.if_(s.eof, done);
    let not_rest = a.label();
    a.ifn(dd, not_rest);
    a.flag(k::F_HAS_REST);
    a.adv();
    a.jmp(done);
    a.bind(not_rest);
    emit_field_pat(a, g);
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.exit();
    a.close();
    a.ret();
    a.bind(range2);
    emit_range(a, g);
    a.ret();
    // `builtin # deref(p)` (`deref_patterns`, what `deref!(p)` expands to): a `PAT_BOX` flagged `F_PAT_DEREF`.
    a.bind(derefp);
    a.open(k::PAT_BOX);
    a.flag(k::F_PAT_DEREF);
    a.adv();
    a.adv();
    a.exp(s.ident);
    a.enter();
    a.call(r.pat);
    a.exit();
    a.close();
    a.ret();
    a.bind(err);
    a.err();
}
