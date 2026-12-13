//! Items: units, item lists, and every item kind.

use super::G;
use crate::ast as k;
use crate::classes as c;
use crate::isa::Look;
use crate::program::{Asm, Label, Set};

pub fn define(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;

    // Units: a file (one `FILE` node) or the contents of a large item list queued by `spawn`.
    a.def(r.unit_file, "unit_file");
    let (done, split_done) = (a.label(), a.label());
    a.if_(s.eof, done);
    a.open(k::FILE);
    a.splitif(split_done);
    a.call(r.inner_attrs);
    items_until_eof(a, g);
    a.bind(split_done);
    a.close();
    a.bind(done);
    a.ret();

    a.def(r.unit_items, "unit_items");
    let split_done = a.label();
    a.splitif(split_done);
    a.call(r.inner_attrs);
    items_until_eof(a, g);
    a.bind(split_done);
    a.ret();

    // item_list_body: `{ inner attrs, items }` as an ITEM_LIST node; big lists become their own unit.
    a.def(r.item_list_body, "item_list_body");
    a.open(k::ITEM_LIST);
    let done = a.label();
    a.spawn(done);
    a.enter();
    a.call(r.inner_attrs);
    items_until_eof(a, g);
    a.exit();
    a.bind(done);
    a.close();
    a.ret();

    define_item(a, g);
}

fn items_until_eof(a: &mut Asm, g: &G) {
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    a.if_(g.s.eof, done);
    a.call(g.r.item);
    a.jmp(top);
    a.bind(done);
}

fn delim(a: &mut Asm) {
    a.open(k::DELIM);
    a.skipg();
    a.close();
}

fn kw(a: &mut Asm, cls: &[u8]) -> Set {
    a.s(cls)
}

fn const_init(a: &mut Asm, g: &G) {
    a.when(g.s.eq, |a| {
        a.flag(k::F_HAS_INIT);
        a.adv();
        a.open(k::CONST_INIT);
        a.skipx(g.s.semi, false);
        a.close();
    });
}

fn define_item(a: &mut Asm, g: &G) {
    let s = &g.s;
    let r = &g.r;
    a.def(r.item, "item");
    a.open(k::FN);
    a.when(s.attr_start, |a| a.call(r.attrs));
    a.when(s.kw_pub, |a| a.call(r.vis));

    // Qualifier loop: `default`, `const`, `async`, `gen`, `unsafe`, `safe`, `auto`, `extern "abi"`.
    let q = a.label();
    let head = a.label();
    let qs: Vec<Label> = (0..10).map(|_| a.label()).collect();
    let (q_default, q_const, q_async, q_gen, q_unsafe, q_safe, q_auto, q_extern, q_final, q_impl) =
        (qs[0], qs[1], qs[2], qs[3], qs[4], qs[5], qs[6], qs[7], qs[8], qs[9]);
    a.bind(q);
    a.switch(
        &[
            (&[c::DEFAULT], q_default),
            (&[c::KW_CONST], q_const),
            (&[c::KW_ASYNC], q_async),
            (&[c::KW_GEN], q_gen),
            (&[c::KW_UNSAFE], q_unsafe),
            (&[c::SAFE], q_safe),
            (&[c::AUTO], q_auto),
            (&[c::KW_EXTERN], q_extern),
            (&[c::KW_FINAL], q_final),
            (&[c::KW_IMPL], q_impl),
        ],
        head,
    );
    let sets = [
        (
            q_default,
            c::DEFAULT,
            vec![
                c::KW_FN,
                c::KW_UNSAFE,
                c::KW_CONST,
                c::KW_ASYNC,
                c::KW_IMPL,
                c::KW_TYPE,
                c::KW_EXTERN,
                c::SAFE,
                c::KW_STATIC,
                c::KW_GEN,
                c::AUTO,
                c::KW_TRAIT,
                c::KW_FINAL,
            ],
            k::F_DEFAULT,
        ),
        (
            q_final,
            c::KW_FINAL,
            vec![c::KW_FN, c::KW_UNSAFE, c::KW_CONST, c::KW_ASYNC, c::KW_EXTERN, c::KW_GEN, c::SAFE, c::DEFAULT],
            k::F_FINAL,
        ),
        (
            q_const,
            c::KW_CONST,
            vec![c::KW_FN, c::KW_UNSAFE, c::KW_EXTERN, c::KW_ASYNC, c::KW_IMPL, c::KW_TRAIT, c::KW_GEN],
            k::F_CONST,
        ),
        (q_async, c::KW_ASYNC, vec![c::KW_FN, c::KW_UNSAFE, c::KW_EXTERN, c::KW_GEN], k::F_ASYNC),
        (q_gen, c::KW_GEN, vec![c::KW_FN, c::KW_UNSAFE, c::KW_EXTERN, c::KW_ASYNC], k::F_GEN),
        (
            q_unsafe,
            c::KW_UNSAFE,
            // `unsafe static` in an `unsafe extern` block. `unsafe mod` parses as rustc's parser takes it (its AST
            // check rejects it later): an attribute macro may take it as input.
            vec![
                c::KW_FN,
                c::KW_EXTERN,
                c::KW_IMPL,
                c::KW_TRAIT,
                c::AUTO,
                c::KW_ASYNC,
                c::KW_CONST,
                c::KW_GEN,
                c::KW_STATIC,
                c::KW_MOD,
            ],
            k::F_UNSAFE,
        ),
        (q_safe, c::SAFE, vec![c::KW_FN, c::KW_STATIC, c::KW_UNSAFE, c::KW_EXTERN], k::F_SAFE),
        (q_auto, c::AUTO, vec![c::KW_TRAIT], k::F_AUTO),
    ];
    for (l, first, next, flag) in sets {
        a.bind(l);
        let (fs, ns) = (kw(a, &[first]), kw(a, &next));
        a.ifn((fs, ns), head);
        a.flag(flag);
        a.adv();
        a.jmp(q);
    }
    // `impl(self)` / `impl(crate)` / `impl(in path)` restriction before `trait` (nightly impl restrictions).
    a.bind(q_impl);
    let restricted = a.label();
    a.ifx(Look::VisParen, 0, false, restricted);
    a.jmp(head);
    a.bind(restricted);
    a.open(k::IMPL_RESTRICT);
    a.adv();
    let (r_in, r_crate, r_self, r_super, r_done, r_err) =
        (a.label(), a.label(), a.label(), a.label(), a.label(), a.label());
    a.enter();
    a.switch(
        &[(&[c::KW_IN], r_in), (&[c::KW_CRATE], r_crate), (&[c::KW_SELF_LOWER], r_self), (&[c::KW_SUPER], r_super)],
        r_err,
    );
    for (l, v) in [(r_crate, k::VIS_CRATE), (r_self, k::VIS_SELF), (r_super, k::VIS_SUPER)] {
        a.bind(l);
        a.flag(v);
        a.adv();
        a.jmp(r_done);
    }
    a.bind(r_in);
    a.flag(k::VIS_IN);
    a.adv();
    a.call(r.path_segs_mod);
    a.jmp(r_done);
    a.bind(r_err);
    a.err();
    a.bind(r_done);
    a.exit();
    a.close();
    a.jmp(q);
    a.bind(q_extern);
    let ext_crate = (kw(a, &[c::KW_EXTERN]), kw(a, &[c::KW_CRATE]));
    a.if_(ext_crate, head);
    a.flag(k::F_EXTERN);
    a.call(r.abi);
    a.jmp(q);

    // Head dispatch.
    a.bind(head);
    let ls: Vec<Label> = (0..20).map(|_| a.label()).collect();
    let [
        fn_l,
        struct_l,
        enum_l,
        trait_l,
        impl_l,
        type_l,
        static_l,
        const_l,
        mod_l,
        use_l,
        extcrate_l,
        extblock_l,
        macro2_l,
        union_l,
        mr_l,
        mac_l,
        err,
        end,
        ..,
    ] = ls[..]
    else {
        unreachable!()
    };
    let mac_cls: Vec<u8> = crate::program::path_segment_classes().into_iter().chain([c::COLONCOLON]).collect();
    a.switch(
        &[
            (&mac_cls, mac_l), // first: later arms override it for `union` and `macro_rules`
            (&[c::KW_FN], fn_l),
            (&[c::KW_STRUCT], struct_l),
            (&[c::KW_ENUM], enum_l),
            (&[c::KW_TRAIT], trait_l),
            (&[c::KW_IMPL], impl_l),
            (&[c::KW_TYPE], type_l),
            (&[c::KW_STATIC], static_l),
            (&[c::KW_CONST], const_l),
            (&[c::KW_MOD], mod_l),
            (&[c::KW_USE], use_l),
            (&[c::KW_EXTERN], extcrate_l),
            (&[c::LBRACE], extblock_l),
            (&[c::KW_MACRO], macro2_l),
            (&[c::UNION], union_l),
            (&[c::MACRO_RULES], mr_l),
            (&[c::REUSE], ls[18]),
        ],
        err,
    );

    // fn
    a.bind(fn_l);
    a.adv();
    a.paytok();
    a.exp(s.ident);
    a.when(s.lt, |a| a.call(r.generics));
    a.call(r.params);
    a.when(s.arrow, |a| {
        a.flag(k::F_HAS_RET);
        a.adv();
        a.call(r.ty);
    });
    // Contract clauses (`contract_requires { .. }`, `contract_ensures { .. }`, contracts_internals): an identifier
    // and a block can only be one here. They make no node: checks are off (`-Zcontract-checks` is not taken), where
    // rustc evaluates nothing of them either.
    let contract = (s.ident, s.lbrace);
    let skip_contracts = |a: &mut Asm| {
        let (top, done) = (a.label(), a.label());
        a.bind(top);
        a.ifn(contract, done);
        a.adv();
        a.skipg();
        a.jmp(top);
        a.bind(done);
    };
    skip_contracts(a);
    a.when(s.kw_where, |a| a.call(r.where_clause));
    skip_contracts(a);
    a.when_else(
        s.lbrace,
        |a| {
            a.open(k::FN_BODY);
            a.skipg();
            a.close();
            a.flag(k::F_HAS_BODY);
        },
        |a| a.exp(s.semi),
    );
    a.jmp(end);

    // struct
    a.bind(struct_l);
    a.setk(k::STRUCT);
    a.adv();
    a.paytok();
    a.exp(s.ident);
    a.when(s.lt, |a| a.call(r.generics));
    a.when(s.kw_where, |a| a.call(r.where_clause));
    let (named, tuple, unit) = (a.label(), a.label(), a.label());
    a.switch(&[(&[c::LBRACE], named), (&[c::LPAREN], tuple)], unit);
    a.bind(named);
    a.flag(k::F_NAMED);
    a.call(r.fields_named);
    a.jmp(end);
    a.bind(tuple);
    a.flag(k::F_TUPLE);
    a.call(r.fields_tuple);
    a.when(s.kw_where, |a| a.call(r.where_clause));
    a.bind(unit);
    a.exp(s.semi);
    a.jmp(end);

    // union
    a.bind(union_l);
    let plain_union = a.s(&[c::UNION]);
    a.ifn((plain_union, s.ident), mac_l);
    a.setk(k::UNION);
    a.adv();
    a.paytok();
    a.exp(s.ident);
    a.when(s.lt, |a| a.call(r.generics));
    a.when(s.kw_where, |a| a.call(r.where_clause));
    a.flag(k::F_NAMED);
    a.call(r.fields_named);
    a.jmp(end);

    // enum
    a.bind(enum_l);
    a.setk(k::ENUM);
    a.adv();
    a.paytok();
    a.exp(s.ident);
    a.when(s.lt, |a| a.call(r.generics));
    a.when(s.kw_where, |a| a.call(r.where_clause));
    a.comma_group(s.eof, s.comma, |a| a.call(r.variant));
    a.jmp(end);

    // trait / trait alias
    a.bind(trait_l);
    a.setk(k::TRAIT);
    a.adv();
    a.paytok();
    a.exp(s.ident);
    a.when(s.lt, |a| a.call(r.generics));
    a.when(s.colon, |a| {
        a.adv();
        a.call(r.bounds);
    });
    a.when(s.kw_where, |a| a.call(r.where_clause));
    a.when_else(
        s.eq,
        |a| {
            a.flag(k::F_ALIAS);
            a.adv();
            a.call(r.bounds);
            a.when(s.kw_where, |a| a.call(r.where_clause));
            a.exp(s.semi);
        },
        |a| a.call(r.item_list_body),
    );
    a.jmp(end);

    // impl
    a.bind(impl_l);
    a.setk(k::IMPL);
    a.call(r.reuse_impl_head);
    a.call(r.item_list_body);
    a.jmp(end);

    // impl_head: at `impl`, up to the item list (also for `reuse impl`).
    a.def(r.reuse_impl_head, "impl_head");
    a.adv();
    let gen_l = a.label();
    let nogen = a.label();
    let gen_first = a.s(&[c::GT, c::LIFETIME, c::KW_CONST, c::HASH, c::DOC_OUTER]);
    let gen_second = a.s(&[c::COMMA, c::GT, c::COLON, c::EQ]);
    a.if_((s.lt, gen_first), gen_l);
    a.if_((s.lt, s.ident, gen_second), gen_l);
    a.jmp(nogen);
    a.bind(gen_l);
    a.call(r.generics);
    a.bind(nogen);
    a.when(s.kw_const, |a| {
        a.flag(k::F_CONST);
        a.adv();
    });
    let neg_next = a.s(&crate::program::path_segment_classes().into_iter().chain([c::COLONCOLON]).collect::<Vec<_>>());
    a.when((s.bang, neg_next), |a| {
        a.flag(k::F_NEG);
        a.adv();
    });
    a.call(r.ty);
    a.when(s.kw_for, |a| {
        a.flag(k::F_TRAIT);
        a.adv();
        a.call(r.ty);
    });
    a.when(s.kw_where, |a| a.call(r.where_clause));
    a.ret();

    // type alias / associated type; `type const NAME: T = v;` (min_generic_const_args) is a `CONST` with
    // `F_TYPE_CONST`
    a.bind(type_l);
    let type_const = a.label();
    let (kw_type, kw_const) = (kw(a, &[c::KW_TYPE]), kw(a, &[c::KW_CONST]));
    a.if_((kw_type, kw_const), type_const);
    a.setk(k::TYPE_ALIAS);
    a.adv();
    a.paytok();
    a.exp(s.ident);
    a.when(s.lt, |a| a.call(r.generics));
    a.when(s.colon, |a| {
        a.adv();
        a.call(r.bounds);
    });
    a.when(s.kw_where, |a| a.call(r.where_clause));
    a.when(s.eq, |a| {
        a.flag(k::F_HAS_TYPE);
        a.adv();
        a.call(r.ty);
    });
    a.when(s.kw_where, |a| a.call(r.where_clause));
    a.exp(s.semi);
    a.jmp(end);

    // static
    a.bind(static_l);
    a.setk(k::STATIC);
    a.adv();
    a.when(s.kw_mut, |a| {
        a.flag(k::F_MUT);
        a.adv();
    });
    a.paytok();
    a.exp(s.name_us);
    a.exp(s.colon);
    a.call(r.ty);
    const_init(a, g);
    a.exp(s.semi);
    a.jmp(end);

    a.bind(type_const);
    a.flag(k::F_TYPE_CONST);
    a.adv();
    // const
    a.bind(const_l);
    a.setk(k::CONST);
    a.adv();
    a.paytok();
    a.exp(s.name_us);
    a.when(s.lt, |a| a.call(r.generics));
    a.exp(s.colon);
    a.call(r.ty);
    const_init(a, g);
    a.when(s.kw_where, |a| a.call(r.where_clause));
    a.exp(s.semi);
    a.jmp(end);

    // mod
    a.bind(mod_l);
    a.setk(k::MOD);
    a.adv();
    a.paytok();
    a.exp(s.ident);
    a.when_else(
        s.lbrace,
        |a| {
            a.flag(k::F_INLINE);
            a.call(r.item_list_body);
        },
        |a| a.exp(s.semi),
    );
    a.jmp(end);

    // use
    a.bind(use_l);
    a.setk(k::USE);
    a.adv();
    a.call(r.use_tree);
    a.exp(s.semi);
    a.jmp(end);

    // extern crate
    a.bind(extcrate_l);
    a.setk(k::EXTERN_CRATE);
    a.adv();
    let kw_crate = kw(a, &[c::KW_CRATE]);
    a.exp(kw_crate);
    a.paytok();
    let mut crate_names = crate::program::ident_like_classes();
    crate_names.push(c::KW_SELF_LOWER);
    let crate_name = a.s(&crate_names);
    a.exp(crate_name);
    a.when(s.kw_as, |a| {
        a.adv();
        a.open(k::NAME);
        a.paytok();
        a.exp(s.name_us);
        a.close();
    });
    a.exp(s.semi);
    a.jmp(end);

    // extern block
    a.bind(extblock_l);
    a.setk(k::EXTERN_BLOCK);
    a.call(r.item_list_body);
    a.jmp(end);

    // macro 2.0
    a.bind(macro2_l);
    a.setk(k::MACRO2);
    a.adv();
    a.paytok();
    a.exp(s.ident);
    a.when(s.lparen, delim);
    delim(a);
    a.jmp(end);

    // macro_rules!
    a.bind(mr_l);
    let mr_bang = (a.s(&[c::MACRO_RULES]), s.bang);
    a.ifn(mr_bang, mac_l);
    a.setk(k::MACRO_RULES);
    a.adv();
    a.adv();
    a.paytok();
    a.exp(s.ident);
    let brace = a.label();
    a.if_(s.lbrace, brace);
    delim(a);
    a.exp(s.semi);
    a.jmp(end);
    a.bind(brace);
    delim(a);
    a.jmp(end);

    // Fn delegation (fn_delegation), rustc's `is_reuse_item`: `reuse` then a path that does not start with `::`, or
    // `impl`; anything else is a macro call (`reuse!(..)`, `reuse::m!(..)`).
    a.bind(ls[18]);
    let reuse_s = a.s(&[c::REUSE]);
    let kw_impl = kw(a, &[c::KW_IMPL]);
    let path_start = a.s(&crate::program::path_segment_classes().into_iter().chain([c::LT]).collect::<Vec<_>>());
    let (reuse_path, reuse_impl) = (a.label(), a.label());
    a.if_((reuse_s, kw_impl), reuse_impl);
    a.if_((reuse_s, path_start), reuse_path);
    a.jmp(mac_l);
    reuse_item(a, g, reuse_path, end);
    // `reuse impl Trait for T { target }`: the impl of every item of `Trait`, as rustc's `impl Trait for T { reuse
    // Trait::* { target } }`: an `IMPL` flagged `F_REUSE_IMPL` whose `ITEM_LIST` holds one glob `REUSE` (no path: the
    // impl's trait) with the target block, all three over the `{ .. }` (or the `;`).
    a.bind(reuse_impl);
    a.adv();
    a.setk(k::IMPL);
    a.flag(k::F_REUSE_IMPL);
    a.call(r.reuse_impl_head);
    a.open(k::ITEM_LIST);
    a.open(k::REUSE);
    a.flag(k::F_REUSE_GLOB);
    reuse_body(a, g);
    a.close();
    a.close();
    a.jmp(end);

    // macro invocation in item position
    a.bind(mac_l);
    a.setk(k::MACRO_CALL);
    a.call(r.path_segs_mod);
    a.exp(s.bang);
    let brace = a.label();
    a.if_(s.lbrace, brace);
    delim(a);
    a.exp(s.semi);
    a.jmp(end);
    a.bind(brace);
    delim(a);
    a.jmp(end);

    a.bind(err);
    a.err();
    a.bind(end);
    a.close();
    a.ret();
}

/// `reuse path [as name] [{ target }|;]`, `reuse prefix::{a, b as c} ..`, `reuse prefix::* ..` at `reuse` (the item
/// node is open): a `REUSE` whose first child after attributes and visibility is the path (`E_PATH`, `<T as Trait>::`
/// allowed, the suffix `::*` / `::{..}` not part of it), then a `NAME` (rename) or the `REUSE_ITEM`s, then the target
/// block as an `FN_BODY` (`F_HAS_BODY`).
fn reuse_item(a: &mut Asm, g: &G, at: Label, end: Label) {
    let s = &g.s;
    a.bind(at);
    a.setk(k::REUSE);
    a.adv();
    let (q, path_done) = (a.label(), a.label());
    a.if_(s.lt, q);
    a.call(g.r.path_expr);
    a.jmp(path_done);
    a.bind(q);
    super::types::qpath_tail(a, g, k::E_PATH, g.r.path_seg_ty, g.r.path_seg_mod, true);
    a.bind(path_done);
    let star = a.s(&[c::STAR]);
    let (glob, list, body) = (a.label(), a.label(), a.label());
    a.if_((s.cc, star), glob);
    a.if_((s.cc, s.lbrace), list);
    rename(a, g);
    a.jmp(body);
    a.bind(glob);
    a.flag(k::F_REUSE_GLOB);
    a.adv();
    a.adv();
    a.jmp(body);
    a.bind(list);
    a.flag(k::F_REUSE_LIST);
    a.adv();
    let name_self = a.s(&crate::program::path_segment_classes());
    a.comma_group(s.eof, s.comma, |a| {
        a.open(k::REUSE_ITEM);
        a.paytok();
        a.exp(name_self);
        rename(a, g);
        a.close();
    });
    a.bind(body);
    reuse_body(a, g);
    a.jmp(end);
}

/// `as name`: a `NAME` child.
fn rename(a: &mut Asm, g: &G) {
    let s = &g.s;
    a.when(s.kw_as, |a| {
        a.adv();
        a.open(k::NAME);
        a.paytok();
        a.exp(s.name_us);
        a.close();
    });
}

/// The target block of a delegation as an opaque `FN_BODY` (`F_HAS_BODY` on the open node), or `;`.
fn reuse_body(a: &mut Asm, g: &G) {
    let s = &g.s;
    a.when_else(
        s.lbrace,
        |a| {
            a.open(k::FN_BODY);
            a.skipg();
            a.close();
            a.flag(k::F_HAS_BODY);
        },
        |a| a.exp(s.semi),
    );
}
