//! Struct and enum bodies: fields, variants, and `use` trees.

use super::G;
use crate::ast as k;
use crate::classes as c;
use crate::program::Asm;

pub fn define(a: &mut Asm, g: &G) {
    define_fields(a, g);
    define_use_tree(a, g);
}

fn define_fields(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;
    a.def(r.fields_named, "fields_named");
    a.open(k::FIELDS);
    a.flag(k::F_NAMED);
    a.comma_group(s.eof, s.comma, |a| {
        a.open(k::FIELD);
        a.when(s.attr_start, |a| a.call(r.attrs));
        a.when(s.kw_pub, |a| a.call(r.vis));
        a.paytok();
        a.exp(s.ident);
        a.exp(s.colon);
        a.call(r.ty);
        a.when(s.eq, |a| {
            a.adv();
            a.open(k::CONST_INIT);
            a.skipx(s.comma, true);
            a.close();
        });
        a.close();
    });
    a.close();
    a.ret();

    a.def(r.fields_tuple, "fields_tuple");
    a.open(k::FIELDS);
    a.flag(k::F_TUPLE);
    a.comma_group(s.eof, s.comma, |a| {
        a.open(k::FIELD);
        a.when(s.attr_start, |a| a.call(r.attrs));
        a.when(s.kw_pub, |a| a.call(r.vis));
        a.call(r.ty);
        a.close();
    });
    a.close();
    a.ret();

    a.def(r.variant, "variant");
    a.open(k::VARIANT);
    a.when(s.attr_start, |a| a.call(r.attrs));
    a.paytok();
    a.exp(s.ident);
    let (tuple, named, after) = (a.label(), a.label(), a.label());
    a.switch(&[(&[c::LPAREN], tuple), (&[c::LBRACE], named)], after);
    a.bind(tuple);
    a.flag(k::F_TUPLE);
    a.call(r.fields_tuple);
    a.jmp(after);
    a.bind(named);
    a.flag(k::F_NAMED);
    a.call(r.fields_named);
    a.bind(after);
    a.when(s.eq, |a| {
        a.adv();
        a.open(k::DISCR);
        a.skipx(s.comma, true);
        a.close();
    });
    a.close();
    a.ret();
}

fn define_use_tree(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;
    a.def(r.use_tree, "use_tree");
    a.open(k::USE_TREE);
    a.when(s.cc, |a| {
        a.flag(k::F_GLOBAL);
        a.adv();
    });
    let (top, glob, group, seg, done) = (a.label(), a.label(), a.label(), a.label(), a.label());
    let star = a.s(&[c::STAR]);
    let _ = star;
    a.bind(top);
    let pathseg_cls = crate::program::path_segment_classes();
    a.switch(&[(&[c::STAR], glob), (&[c::LBRACE], group), (&pathseg_cls, seg)], done);
    a.bind(glob);
    a.flag(k::F_GLOB);
    a.adv();
    a.jmp(done);
    a.bind(group);
    a.flag(k::F_GROUP);
    a.comma_group(s.eof, s.comma, |a| a.call(r.use_tree));
    a.jmp(done);
    a.bind(seg);
    a.leaf(k::PATH_SEG);
    a.when(s.cc, |a| {
        a.adv();
        a.jmp(top);
    });
    a.when(s.kw_as, |a| {
        a.adv();
        a.paytok();
        a.exp(s.name_us);
    });
    a.bind(done);
    a.close();
    a.ret();
}
