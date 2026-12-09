//! Attributes, visibility, ABI strings, binders.

use super::G;
use crate::ast as k;
use crate::classes as c;
use crate::isa::Look;
use crate::program::Asm;

pub fn define(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;

    // attrs: outer attributes and doc comments. Doc comments produce no node; a run of them is skipped by one
    // instruction and the dispatch repeated.
    a.def(r.attrs, "attrs");
    let (done, doc, hash) = (a.label(), a.label(), a.label());
    let table = a.switch(&[(&[c::DOC_OUTER], doc), (&[c::HASH], hash)], a.ret_target());
    a.bind(doc);
    a.skipset(s.doc_outer);
    a.switch_again(table);
    a.bind(hash);
    a.ifn((s.hash, s.lbrack), done);
    a.attr(k::ATTR);
    a.switch_again(table);
    a.bind(done);
    a.ret();

    // inner_attrs: `#![..]` and `//!` at the start of a file or item list.
    a.def(r.inner_attrs, "inner_attrs");
    let (done, doc, hash) = (a.label(), a.label(), a.label());
    let (bang_s, lbrack_s) = (s.bang, s.lbrack);
    let doc_inner = a.s(&[c::DOC_INNER]);
    let table = a.switch(&[(&[c::DOC_INNER], doc), (&[c::HASH], hash)], a.ret_target());
    a.bind(doc);
    a.skipset(doc_inner);
    a.switch_again(table);
    a.bind(hash);
    a.ifn((s.hash, bang_s, lbrack_s), done);
    a.attr(k::ATTR);
    a.switch_again(table);
    a.bind(done);
    a.ret();

    // vis: at `pub`.
    a.def(r.vis, "vis");
    let (in_l, crate_l, self_l, super_l) = (a.label(), a.label(), a.label(), a.label());
    let kw = |a: &mut Asm, cls| a.s(&[cls]);
    let (k_in, k_crate, k_self, k_super) =
        (kw(a, c::KW_IN), kw(a, c::KW_CRATE), kw(a, c::KW_SELF_LOWER), kw(a, c::KW_SUPER));
    let plain = a.label();
    a.ifx(Look::VisParen, 0, true, plain);
    a.if_((s.kw_pub, s.lparen, k_in), in_l);
    a.if_((s.kw_pub, s.lparen, k_crate), crate_l);
    a.if_((s.kw_pub, s.lparen, k_self), self_l);
    a.if_((s.kw_pub, s.lparen, k_super), super_l);
    a.bind(plain);
    a.flag(k::VIS_PUB);
    a.adv();
    a.ret();
    for (l, v) in [(crate_l, k::VIS_CRATE), (self_l, k::VIS_SELF), (super_l, k::VIS_SUPER)] {
        a.bind(l);
        a.flag(v);
        a.adv();
        a.enter();
        a.adv();
        a.exit();
        a.ret();
    }
    a.bind(in_l);
    a.flag(k::VIS_IN);
    a.adv();
    a.enter();
    a.open(k::VIS_PATH);
    a.adv();
    a.call(r.path_segs_mod);
    a.close();
    a.exit();
    a.ret();

    // abi: `extern` with an optional string literal. Payload = token index of the string.
    a.def(r.abi, "abi");
    a.open(k::ABI);
    a.adv();
    let lit_str = a.s(&[c::LIT_STR]);
    a.when(lit_str, |a| {
        a.paypos();
        a.adv();
    });
    a.close();
    a.ret();

    // binder: `for<'a, 'b>`.
    a.def(r.binder, "binder");
    a.open(k::BINDER);
    a.adv();
    a.exp(s.lt);
    a.call(r.gparams);
    a.close();
    a.ret();
}
