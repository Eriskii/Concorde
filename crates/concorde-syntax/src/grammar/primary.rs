//! Primary expressions with their own rules: paths, macro calls, struct literals, postfix chains, argument lists.
//! `exprs.rs` has the operator loop and the prefix/primary dispatch that jumps here.

use super::G;
use super::exprs::{CTX_ALL, ExprSets};
use crate::ast as k;
use crate::classes as c;
use crate::isa::*;
use crate::program::{Asm, Label};

/// `{ .. }` group of a delimiter leaf: `DELIM` node over the whole group.
fn delim(a: &mut Asm) {
    a.open(k::DELIM);
    a.skipg();
    a.close();
}

/// Primary starting with a path: plain path, macro invocation, struct literal, `builtin # name(..)`.
pub(super) fn define_path_primary(a: &mut Asm, g: &G, x: &ExprSets, path: Label, postfix_table: u16) {
    let s = &g.s;
    let r = &g.r;
    a.bind(path);
    let (plain, mac, strukt, builtin) = (a.label(), a.label(), a.label(), a.label());
    let builtin_s = a.s(&[c::BUILTIN]);
    a.if_((builtin_s, s.hash), builtin);
    a.switchx(Look::PathKind, &[(&[0], plain), (&[1], mac), (&[2], strukt)], plain);

    a.bind(plain);
    a.call(r.path_expr);
    a.switch_again(postfix_table);

    a.bind(builtin);
    a.open(k::E_BUILTIN);
    a.adv();
    a.adv();
    a.paytok();
    a.exp(s.ident);
    delim(a);
    a.close();
    a.switch_again(postfix_table);

    // `path ! delim`: brace-delimited macros end a statement like blocks do.
    a.bind(mac);
    a.open(k::E_MACRO);
    a.call(r.path_segs_mod);
    a.exp(s.bang);
    let brace = a.label();
    a.if_(s.lbrace, brace);
    delim(a);
    a.close();
    a.switch_again(postfix_table);
    a.bind(brace);
    delim(a);
    a.close();
    a.blkmark_macro();
    a.switch_again(postfix_table);

    // `Path { field: expr, .. }`
    a.bind(strukt);
    a.open(k::E_STRUCT);
    a.call(r.path_expr);
    a.enter();
    let (end, split_done) = (a.label(), a.label());
    a.splitbody(3, split_done);
    a.call(r.fields);
    a.bind(split_done);
    a.bind(end);
    a.exit();
    a.close();
    a.switch_again(postfix_table);
    let _ = x;
}

/// `postfix`: `?`, `.field`, `.method(..)`, `.await`, `.yield`, `(..)` calls and `[..]` indexing, in a loop.
pub(super) fn define_postfix(a: &mut Asm, g: &G, x: &ExprSets) -> u16 {
    let s = &g.s;
    let r = &g.r;
    a.def(r.postfix, "postfix");
    let (top, dot, call, index, try_l, exit) = (a.label(), a.label(), a.label(), a.label(), a.label(), a.label());
    a.bind(top);
    let table = a.switch(
        &[(&[c::DOT], dot), (&[c::QUESTION], try_l), (&[c::LPAREN], call), (&[c::LBRACK], index)],
        a.ret_target(),
    );
    let wrap_loop = |a: &mut Asm, l: Label, kind: u16, body: &dyn Fn(&mut Asm)| {
        a.bind(l);
        a.wrap(kind);
        body(a);
        a.close();
        a.jmp(top);
    };
    a.bind(exit);
    a.ret();
    wrap_loop(a, try_l, k::E_TRY, &|a| a.adv());
    // Call and index do not continue a block-like expression that ended a statement.
    a.bind(call);
    a.ifx(Look::BlkDone, 0, false, exit);
    a.wrap(k::E_CALL);
    a.call(r.call_args);
    a.close();
    a.jmp(top);
    a.bind(index);
    a.ifx(Look::BlkDone, 0, false, exit);
    a.wrap(k::E_INDEX);
    a.enter();
    a.callx(r.expr, 0, CTX_ALL);
    a.exit();
    a.close();
    a.jmp(top);

    // After a `.`
    a.bind(dot);
    let (method, field, await_l, tfield, ffield, bad, pmatch) =
        (a.label(), a.label(), a.label(), a.label(), a.label(), a.label(), a.label());
    let (dot_s, await_s, match_s, yield_s) = (a.s(&[c::DOT]), a.s(&[c::KW_AWAIT]), a.s(&[c::KW_MATCH]), a.s(&[c::KW_YIELD]));
    let pyield = a.label();
    let (use_s, puse) = (a.s(&[c::KW_USE]), a.label());
    let (int_s, float_s) = (a.s(&[c::LIT_INT]), a.s(&[c::LIT_FLOAT]));
    a.if_((dot_s, s.ident, s.cc), method);
    a.if_((dot_s, s.ident, s.lparen), method);
    a.if_((dot_s, s.ident), field);
    a.if_((dot_s, await_s), await_l);
    a.if_((dot_s, match_s, s.lbrace), pmatch);
    a.if_((dot_s, yield_s), pyield);
    a.if_((dot_s, use_s), puse);
    a.if_((dot_s, int_s), tfield);
    a.if_((dot_s, float_s), ffield);
    a.jmp(bad);
    a.bind(bad);
    a.err();
    wrap_loop(a, method, k::E_METHOD, &|a| {
        a.adv();
        a.call(r.path_seg_mod);
        a.call(r.call_args);
    });
    wrap_loop(a, field, k::E_FIELD, &|a| {
        a.adv();
        a.paytok();
        a.adv();
    });
    wrap_loop(a, await_l, k::E_AWAIT, &|a| { a.adv(); a.adv(); });
    // `x.use` (ergonomic_clones).
    wrap_loop(a, puse, k::E_USE, &|a| { a.adv(); a.adv(); });
    // `x.match { arms }` (postfix_match): the `E_MATCH` of `match x { arms }`, the receiver its scrutinee.
    wrap_loop(a, pmatch, k::E_MATCH, &|a| {
        a.adv();
        a.adv();
        a.enter();
        a.call(r.inner_attrs);
        a.call(r.arms);
        a.exit();
    });
    // `x.yield` (postfix yield): the `E_YIELD` of `yield x`.
    wrap_loop(a, pyield, k::E_YIELD, &|a| { a.flag(k::F_HAS_VALUE); a.adv(); a.adv(); });
    wrap_loop(a, tfield, k::E_TUPLE_FIELD, &|a| { a.adv(); a.paypos(); a.adv(); });
    // `x.0.1`: the lexer's float token `0.1` is two tuple fields over one token.
    a.bind(ffield);
    a.wrap(k::E_TUPLE_FIELD);
    a.flag(k::F_TF_FIRST);
    a.adv();
    a.paypos();
    a.adv();
    a.close();
    // `x.0.$m(..)` / `x.0.$n`: before a `$` the lexer makes `0.` a float, as rustc's does (ordered-float's
    // `self.0.$method(other.0)` and zvariant's `self.0.$n.signature()`): the field, then the method, named field,
    // tuple index, or `await` the `.` ends in.
    let (fmethod, ffield_name, ftfield, fawait) = (a.label(), a.label(), a.label(), a.label());
    a.if_((s.ident, s.cc), fmethod);
    a.if_((s.ident, s.lparen), fmethod);
    a.if_(s.ident, ffield_name);
    a.if_(int_s, ftfield);
    a.if_(await_s, fawait);
    a.wrap(k::E_TUPLE_FIELD);
    a.flag(k::F_TF_SECOND);
    a.paypos_back(1);
    a.close();
    a.jmp(top);
    wrap_loop(a, fmethod, k::E_METHOD, &|a| { a.call(r.path_seg_mod); a.call(r.call_args); });
    wrap_loop(a, ffield_name, k::E_FIELD, &|a| { a.paytok(); a.adv(); });
    wrap_loop(a, ftfield, k::E_TUPLE_FIELD, &|a| { a.paypos(); a.adv(); });
    wrap_loop(a, fawait, k::E_AWAIT, &|a| { a.adv(); });
    let _ = x;
    table
}

/// Path expressions (`path_expr`) and struct literal fields.
pub(super) fn define_paths(a: &mut Asm, g: &G, _x: &ExprSets) {
    let s = &g.s;
    let r = &g.r;
    // path_expr: `E_PATH` over a plain or qualified path.
    a.def(r.path_expr, "path_expr");
    let (q, slow) = (a.label(), a.label());
    a.path(k::E_PATH, 0, slow);
    a.ret();
    a.bind(slow);
    a.if_(s.lt, q);
    a.open(k::E_PATH);
    a.call(r.path_segs_mod);
    a.close();
    a.ret();
    a.bind(q);
    super::types::qpath(a, g, k::E_PATH, r.path_seg_mod);
    a.ret();

    // fields: struct literal fields until the end of the group, then `..base`.
    a.def(r.fields, "fields");
    let (top, done, base) = (a.label(), a.label(), a.label());
    let dd = a.s(&[c::DOTDOT]);
    a.bind(top);
    a.if_(s.eof, done);
    a.if_(dd, base);
    a.call(r.field_init);
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(base);
    a.flag(k::F_STRUCT_REST);
    a.adv();
    a.if_(s.eof, done);
    a.flag(k::F_HAS_BASE);
    a.callx(r.expr, 0, CTX_ALL);
    a.bind(done);
    a.ret();

    a.def(r.field_init, "field_init");
    a.open(k::E_FIELD_INIT);
    a.when(s.attr_start, |a| a.call(r.attrs));
    let (named, num, short, done) = (a.label(), a.label(), a.label(), a.label());
    let int_s = a.s(&[c::LIT_INT]);
    a.if_((int_s, s.colon), num);
    a.ifn((s.ident, s.colon), short);
    a.bind(named);
    a.paytok();
    a.adv();
    a.adv();
    a.callx(r.expr, 0, CTX_ALL);
    a.jmp(done);
    a.bind(num);
    a.flag(k::F_FI_NUMERIC);
    a.paypos();
    a.adv();
    a.adv();
    a.callx(r.expr, 0, CTX_ALL);
    a.jmp(done);
    a.bind(short);
    a.flag(k::F_FI_SHORTHAND);
    a.paytok();
    a.exp(s.ident);
    a.bind(done);
    a.close();
    a.ret();
}

/// Argument and element lists.
pub(super) fn define_lists(a: &mut Asm, g: &G, _x: &ExprSets) {
    let s = &g.s;
    let r = &g.r;
    // elem: one list element (attributes are sibling leaves).
    a.def(r.elem, "elem");
    a.when(s.attr_start, |a| a.call(r.attrs));
    a.callx(r.expr, 0, CTX_ALL);
    a.ret();

    // elem_list: `elem (, elem)* ,?` until the end of the group.
    a.def(r.elem_list, "elem_list");
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    a.if_(s.eof, done);
    a.when(s.attr_start, |a| a.call(r.attrs));
    a.callx(r.expr, 0, CTX_ALL);
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.ret();

    // call_args: the `(..)` group of a call or method call; the caller's node is open.
    a.def(r.call_args, "call_args");
    a.enter();
    let split_done = a.label();
    a.splitbody(1, split_done);
    a.call(r.elem_list);
    a.bind(split_done);
    a.exit();
    a.ret();
}
