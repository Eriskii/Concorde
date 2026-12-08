//! Bounds, binders, generic parameters and where clauses.

use super::G;
use crate::ast as k;
use crate::classes as c;
use crate::program::Asm;

pub fn define(a: &mut Asm, g: &G) {
    define_bounds(a, g);
    define_generics(a, g);
}

fn define_bounds(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;

    // bounds: `Bound (+ Bound)* +?`, possibly empty.
    a.def(r.bounds, "bounds");
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    a.ifn(s.bound_start, done);
    a.call(r.bound);
    a.ifn(s.plus, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.ret();

    a.def(r.bound, "bound");
    let (life, use_l, tb) = (a.label(), a.label(), a.label());
    a.switch(&[(&[c::LIFETIME], life), (&[c::KW_USE], use_l)], tb);
    a.bind(life);
    a.leaf(k::LIFETIME_BOUND);
    a.ret();
    a.bind(use_l);
    // `use<'a, T>`: precise capturing; children are lifetimes and path segments.
    a.open(k::USE_BOUND);
    a.adv();
    a.exp(s.lt);
    let (top, done) = (a.label(), a.label());
    let leaf_l = a.label();
    a.bind(top);
    a.if_(s.gt, done);
    a.ifn(s.lifetime, leaf_l);
    a.leaf(k::LIFETIME);
    let next = a.label();
    a.jmp(next);
    a.bind(leaf_l);
    a.leaf(k::PATH_SEG);
    a.bind(next);
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.exp(s.gt);
    a.close();
    a.ret();
    a.bind(tb);
    a.open(k::TRAIT_BOUND);
    let (paren, body) = (a.label(), a.label());
    a.if_(s.lparen, paren);
    a.call_bound_body(g);
    a.jmp(body);
    a.bind(paren);
    a.flag(k::F_BOUND_PAREN);
    a.enter();
    a.call_bound_body(g);
    a.exit();
    a.bind(body);
    a.close();
    a.ret();
}

impl Asm {
    /// Prefix modifiers and the path of a trait bound (inline, so `flag` hits the bound node).
    fn call_bound_body(&mut self, g: &G) {
        let s = &g.s;
        let (top, done) = (self.label(), self.label());
        let (q, bang, tilde, brack, cst, asy, forl) =
            (self.label(), self.label(), self.label(), self.label(), self.label(), self.label(), self.label());
        self.bind(top);
        self.switch(
            &[
                (&[c::QUESTION], q),
                (&[c::BANG], bang),
                (&[c::TILDE], tilde),
                (&[c::LBRACK], brack),
                (&[c::KW_CONST], cst),
                (&[c::KW_ASYNC], asy),
                (&[c::KW_FOR], forl),
            ],
            done,
        );
        for (l, f) in [(q, k::F_MAYBE), (bang, k::F_BOUND_NEG), (cst, k::F_BOUND_CONST), (asy, k::F_BOUND_ASYNC)] {
            self.bind(l);
            self.flag(f);
            self.adv();
            self.jmp(top);
        }
        self.bind(tilde);
        self.flag(k::F_TILDE_CONST);
        self.adv();
        self.exp(s.kw_const);
        self.jmp(top);
        self.bind(brack);
        self.flag(k::F_BRACKET_CONST);
        self.enter();
        self.exp(s.kw_const);
        self.exit();
        self.jmp(top);
        self.bind(forl);
        self.call(g.r.binder);
        self.jmp(top);
        self.bind(done);
        self.call(g.r.path_segs_ty);
    }
}

fn define_generics(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;

    // generics: `<params>`.
    a.def(r.generics, "generics");
    a.open(k::GENERICS);
    a.adv();
    a.call(r.gparams);
    a.close();
    a.ret();

    // gparams: after `<`: parameters up to and including the closing `>`.
    a.def(r.gparams, "gparams");
    let (top, done, life, cst, typ) = (a.label(), a.label(), a.label(), a.label(), a.label());
    a.bind(top);
    a.if_(s.gt, done);
    a.open(k::TYPE_PARAM);
    a.when(s.attr_start, |a| a.call(r.attrs));
    a.switch(&[(&[c::LIFETIME], life), (&[c::KW_CONST], cst)], typ);
    a.bind(life);
    a.setk(k::LIFETIME_PARAM);
    a.paytok();
    a.adv();
    let end = a.label();
    a.ifn(s.colon, end);
    a.adv();
    a.while_(s.lifetime, |a| {
        a.leaf(k::LIFETIME);
        a.when(s.plus, |a| a.adv());
    });
    a.jmp(end);
    a.bind(cst);
    a.setk(k::CONST_PARAM);
    a.adv();
    a.paytok();
    a.exp(s.name_us);
    a.exp(s.colon);
    a.call(r.ty);
    a.when(s.eq, |a| {
        a.flag(k::F_HAS_DEFAULT);
        a.adv();
        a.call(r.const_arg);
    });
    a.jmp(end);
    a.bind(typ);
    a.paytok();
    a.exp(s.ident);
    a.when(s.colon, |a| {
        a.adv();
        a.call(r.bounds);
    });
    a.when(s.eq, |a| {
        a.flag(k::F_HAS_DEFAULT);
        a.adv();
        a.call(r.ty);
    });
    a.bind(end);
    a.close();
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.exp(s.gt);
    a.ret();

    // where_clause: at `where`.
    a.def(r.where_clause, "where_clause");
    a.open(k::WHERE);
    a.adv();
    let (top, done, pl, pt) = (a.label(), a.label(), a.label(), a.label());
    a.bind(top);
    a.if_(s.where_end, done);
    a.switch(&[(&[c::LIFETIME], pl)], pt);
    a.bind(pl);
    a.open(k::WHERE_LIFETIME);
    a.paytok();
    a.adv();
    a.exp(s.colon);
    a.while_(s.lifetime, |a| {
        a.leaf(k::LIFETIME);
        a.when(s.plus, |a| a.adv());
    });
    a.close();
    let next = a.label();
    a.jmp(next);
    a.bind(pt);
    a.open(k::WHERE_TYPE);
    a.when(s.kw_for, |a| a.call(r.binder));
    a.call(r.ty);
    a.exp(s.colon);
    a.call(r.bounds);
    a.close();
    a.bind(next);
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.close();
    a.ret();
}
