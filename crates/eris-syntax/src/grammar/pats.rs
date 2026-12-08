//! Patterns and function parameters.

use super::G;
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
    a.ifx(X_SELF_PARAM, 0, false, self_l);
    let ellipsis = a.s(&[c::ELLIPSIS]);
    a.if_(ellipsis, var);
    a.jmp(plain);
    a.bind(var);
    a.flag(k::F_VARIADIC);
    a.adv();
    a.jmp(done);
    a.bind(self_l);
    a.setk(k::SELF_PARAM);
    a.when(s.amp, |a| {
        a.flag(k::F_REF);
        a.adv();
        a.when(s.lifetime, |a| a.leaf(k::LIFETIME));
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

/// Classes that can start a range bound or a path pattern.
fn bound_start() -> Vec<u8> {
    let mut v = path_segment_classes();
    v.extend((c::LIT_INT..=c::LIT_OTHER).chain([c::MINUS, c::COLONCOLON, c::LT, c::KW_TRUE, c::KW_FALSE]));
    v
}

fn define_pats(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;
    let pipe_or_end = a.s(&[c::PIPE]);

    // pat: or-patterns allowed (nested position).
    a.def(r.pat, "pat");
    let (alt, single) = (a.label(), a.label());
    a.ifx(X_PIPE, 0, false, alt);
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
        a.call(r.path_seg_mod);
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
    a.ifx(X_RANGE, 0, true, lit_leaf);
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
    a.skipg();
    a.close();
    a.ret();
    // path based patterns
    a.bind(pathp);
    let (quick, macro_l, tstruct, sstruct, range2) = (a.label(), a.label(), a.label(), a.label(), a.label());
    let quick_follow = a.s(&[c::COLON, c::COMMA, c::AT, c::EOF, c::PIPE, c::EQ, c::RPAREN, c::RBRACK, c::KW_IF]);
    a.if_((s.ident, quick_follow), quick);
    a.ifx(X_AFTER_PATH, s.bang_only, false, macro_l);
    a.ifx(X_AFTER_PATH, s.lparen_only, false, tstruct);
    a.ifx(X_AFTER_PATH, s.lbrace_only, false, sstruct);
    a.ifx(X_RANGE, 0, false, range2);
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
    a.bind(err);
    a.err();
}

fn emit_ident_binding(a: &mut Asm, g: &G) {
    let s = &g.s;
    a.open(k::PAT_IDENT);
    let kw_ref = a.s(&[c::KW_REF]);
    a.when(kw_ref, |a| {
        a.flag(k::F_PAT_REF);
        a.adv();
    });
    a.when(s.kw_mut, |a| {
        a.flag(k::F_PAT_MUT);
        a.adv();
    });
    a.paytok();
    a.exp(s.ident);
    a.when(s.at, |a| {
        a.flag(k::F_HAS_SUB);
        a.adv();
        a.call(g.r.pat_single);
    });
    a.close();
}

fn emit_lit_pat(a: &mut Asm, g: &G) {
    a.open(k::PAT_LIT);
    a.when(g.s.minus, |a| a.adv());
    a.adv();
    a.close();
}

fn emit_range_bound(a: &mut Asm, g: &G) {
    let s = &g.s;
    let (lit, path, done) = (a.label(), a.label(), a.label());
    let lit_cls: Vec<u8> = (c::LIT_INT..=c::LIT_OTHER).chain([c::MINUS, c::KW_TRUE, c::KW_FALSE]).collect();
    a.switch(&[(&lit_cls, lit)], path);
    a.bind(lit);
    emit_lit_pat(a, g);
    a.jmp(done);
    a.bind(path);
    a.call(g.r.pat_path);
    a.bind(done);
    let _ = s;
}

/// `lo..=hi`, `lo..hi`, `lo..`, `..=hi`, `..hi`, positioned at the start of `lo` (or at the operator).
fn emit_range(a: &mut Asm, g: &G) {
    let s = &g.s;
    a.open(k::PAT_RANGE);
    let ops = s.range_ops;
    let (op, lo_done) = (a.label(), a.label());
    a.if_(ops, op);
    emit_range_bound(a, g);
    a.bind(op);
    let _ = lo_done;
    let (excl, incl, bad) = (a.label(), a.label(), a.label());
    a.switch(&[(&[c::DOTDOT], excl), (&[c::DOTDOTEQ, c::ELLIPSIS], incl)], bad);
    a.bind(bad);
    a.err();
    a.bind(incl);
    a.flag(k::F_RANGE_INCL);
    a.bind(excl);
    a.adv();
    let bs = a.s(&bound_start());
    a.when(bs, |a| emit_range_bound(a, g));
    a.close();
}

fn emit_field_pat(a: &mut Asm, g: &G) {
    let s = &g.s;
    a.open(k::PAT_FIELD);
    a.when(s.attr_start, |a| a.call(g.r.attrs));
    let (named, short, done) = (a.label(), a.label(), a.label());
    let name_cls: Vec<u8> = ident_like_classes().into_iter().chain([c::LIT_INT]).collect();
    let name_set = a.s(&name_cls);
    a.if_((name_set, s.colon), named);
    a.bind(short);
    let kw_ref = a.s(&[c::KW_REF]);
    a.when(kw_ref, |a| {
        a.flag(k::F_PAT_REF);
        a.adv();
    });
    a.when(s.kw_mut, |a| {
        a.flag(k::F_PAT_MUT);
        a.adv();
    });
    a.flag(k::F_SHORTHAND);
    a.paytok();
    a.exp(s.ident);
    a.jmp(done);
    a.bind(named);
    a.paytok();
    a.adv();
    a.adv();
    a.call(g.r.pat);
    a.bind(done);
    a.close();
}
