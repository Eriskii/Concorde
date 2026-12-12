//! Pattern building blocks shared by the `pat` rules in `pats.rs`: identifier bindings, literal patterns, ranges and
//! struct pattern fields.

use super::G;
use crate::ast as k;
use crate::classes as c;
use crate::program::{Asm, ident_like_classes, path_segment_classes};

/// Classes that can start a range bound or a path pattern.
pub(super) fn bound_start() -> Vec<u8> {
    let mut v = path_segment_classes();
    v.extend((c::LIT_INT..=c::LIT_OTHER).chain([c::MINUS, c::COLONCOLON, c::LT, c::KW_TRUE, c::KW_FALSE]));
    v
}

pub(super) fn emit_ident_binding(a: &mut Asm, g: &G) {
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

pub(super) fn emit_lit_pat(a: &mut Asm, g: &G) {
    a.open(k::PAT_LIT);
    a.when(g.s.minus, |a| a.adv());
    a.adv();
    a.close();
}

pub(super) fn emit_range_bound(a: &mut Asm, g: &G) {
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
pub(super) fn emit_range(a: &mut Asm, g: &G) {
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

pub(super) fn emit_field_pat(a: &mut Asm, g: &G) {
    let s = &g.s;
    a.open(k::PAT_FIELD);
    a.when(s.attr_start, |a| a.call(g.r.attrs));
    let (named, short, boxed, done) = (a.label(), a.label(), a.label(), a.label());
    let name_cls: Vec<u8> = ident_like_classes().into_iter().chain([c::LIT_INT]).collect();
    let name_set = a.s(&name_cls);
    a.if_((name_set, s.colon), named);
    let kw_box = a.s(&[c::KW_BOX]);
    a.if_(kw_box, boxed);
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
    a.jmp(done);
    // `box [ref] [mut] name` (rustc's `parse_pat_field` with `box_patterns`): the tree of `name: box [ref] [mut] name`,
    // a named field over a box pattern of a binding. The field's payload must be read at the name, so `box`, `ref` and
    // `mut` are stepped over first, one path per combination, and the box and binding nodes start at the name.
    a.bind(boxed);
    a.adv();
    let kw_ref = a.s(&[c::KW_REF]);
    let (ref_mut, ref_only, mut_only) = (a.label(), a.label(), a.label());
    a.if_((kw_ref, s.kw_mut), ref_mut);
    a.if_(kw_ref, ref_only);
    a.if_(s.kw_mut, mut_only);
    let tail = |a: &mut Asm, flags: u32| {
        a.paytok();
        a.open(k::PAT_BOX);
        a.open(k::PAT_IDENT);
        if flags != 0 {
            a.flag(flags);
        }
        a.paytok();
        a.exp(s.ident);
        a.close();
        a.close();
        a.jmp(done);
    };
    tail(a, 0);
    a.bind(ref_mut);
    a.adv();
    a.adv();
    tail(a, k::F_PAT_REF | k::F_PAT_MUT);
    a.bind(ref_only);
    a.adv();
    tail(a, k::F_PAT_REF);
    a.bind(mut_only);
    a.adv();
    tail(a, k::F_PAT_MUT);
    a.bind(done);
    a.close();
}
