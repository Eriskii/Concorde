//! Blocks, statements and the entry rules of body units. Control flow, `match` and closures are in `control.rs`.

use super::G;
use super::exprs::{CTX_ALL, ExprSets};
use crate::ast as k;
use crate::classes as c;
use crate::isa::*;
use crate::program::{Asm, Label};

pub fn define(a: &mut Asm, g: &G, x: &ExprSets) {
    define_blocks(a, g, x);
    define_stmts(a, g, x);
    super::control::define(a, g, x);
    define_entries(a, g, x);
}

/// Blocks: `block_expr` (`{ .. }` as an `E_BLOCK` node), `block_body` (contents of the group, the node is open),
/// `qual_block` (`unsafe`/`const`/`async`/`gen`/`try`/`move` blocks) and labeled expressions.
fn define_blocks(a: &mut Asm, g: &G, _x: &ExprSets) {
    let s = &g.s;
    let r = &g.r;
    a.def(r.block_expr, "block_expr");
    a.open(k::E_BLOCK);
    a.call(r.block_body);
    a.close();
    a.ret();

    // block_body: at `{`; inner attributes, then statements. Big groups are cut into statement chunks.
    a.def(r.block_body, "block_body");
    a.enter();
    a.call(r.inner_attrs);
    let split_done = a.label();
    a.splitbody(0, split_done);
    a.ctx(0, CTX_TOP);
    a.call(r.stmts);
    a.bind(split_done);
    a.exit();
    a.ret();

    a.def(r.stmts, "stmts");
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    a.if_(s.eof, done);
    a.call(r.stmt);
    a.jmp(top);
    a.bind(done);
    a.ret();

    // qual_block: `unsafe { }`, `const { }`, `try { }`, `async [move] { }`, `gen [move] { }`.
    a.def(r.qual_block, "qual_block");
    a.open(k::E_BLOCK);
    let (top, body) = (a.label(), a.label());
    let ls: Vec<Label> = (0..6).map(|_| a.label()).collect();
    a.bind(top);
    a.switch(
        &[
            (&[c::KW_UNSAFE], ls[0]),
            (&[c::KW_CONST], ls[1]),
            (&[c::KW_TRY], ls[2]),
            (&[c::KW_ASYNC], ls[3]),
            (&[c::KW_GEN], ls[4]),
            (&[c::KW_MOVE], ls[5]),
        ],
        body,
    );
    for (l, f) in [
        (ls[0], k::F_UNSAFE),
        (ls[1], k::F_CONST),
        (ls[2], k::F_TRY),
        (ls[3], k::F_ASYNC),
        (ls[4], k::F_GEN),
        (ls[5], k::F_MOVE),
    ] {
        a.bind(l);
        a.flag(f);
        a.adv();
        a.jmp(top);
    }
    a.bind(body);
    a.call(r.block_body);
    a.close();
    a.ret();

    // labeled: `'a: loop/while/for/{ }`; the label is the first child.
    a.def(r.labeled, "labeled");
    let (l_loop, l_while, l_for, l_block, bad) = (a.label(), a.label(), a.label(), a.label(), a.label());
    let (lt, colon) = (a.s(&[c::LIFETIME]), a.s(&[c::COLON]));
    let (kw_loop, kw_while, kw_for) = (a.s(&[c::KW_LOOP]), a.s(&[c::KW_WHILE]), a.s(&[c::KW_FOR]));
    a.if_((lt, colon, kw_loop), l_loop);
    a.if_((lt, colon, kw_while), l_while);
    a.if_((lt, colon, kw_for), l_for);
    a.if_((lt, colon, s.lbrace), l_block);
    a.bind(bad);
    a.err();
    for (l, kind, flag, tail) in [
        (l_loop, k::E_LOOP, k::F_LABEL, r.loop_tail),
        (l_while, k::E_WHILE, k::F_LABEL, r.while_tail),
        (l_for, k::E_FOR, k::F_LABEL, r.for_tail),
        (l_block, k::E_BLOCK, k::F_BLOCK_LABEL, r.block_body),
    ] {
        a.bind(l);
        a.open(kind);
        a.flag(flag);
        a.leaf(k::LIFETIME);
        a.adv();
        a.call(tail);
        a.close();
        a.ret();
    }
}

fn define_stmts(a: &mut Asm, g: &G, x: &ExprSets) {
    let s = &g.s;
    let r = &g.r;
    a.def(r.stmt, "stmt");
    let (expr_l, let_l, item_l, empty_l, mac_l, super_l) =
        (a.label(), a.label(), a.label(), a.label(), a.label(), a.label());
    a.switchx(
        Look::StmtKind,
        &[(&[0], expr_l), (&[1], let_l), (&[2], item_l), (&[3], empty_l), (&[4], mac_l), (&[5], super_l)],
        expr_l,
    );
    a.bind(empty_l);
    a.adv();
    a.ret();
    a.bind(item_l);
    a.callx(r.item, 0, CTX_INLINE);
    a.ret();

    // let / super let
    a.bind(super_l);
    a.open(k::STMT_LET);
    a.flag(k::F_SUPER);
    a.when(s.attr_start, |a| a.call(r.attrs));
    a.adv();
    let join = a.label();
    a.jmp(join);
    a.bind(let_l);
    a.open(k::STMT_LET);
    a.when(s.attr_start, |a| a.call(r.attrs));
    a.bind(join);
    a.adv();
    a.call(r.pat);
    a.when(s.colon, |a| {
        a.flag(k::F_HAS_TY);
        a.adv();
        a.call(r.ty);
    });
    a.when(s.eq, |a| {
        a.flag(k::F_LET_INIT);
        a.adv();
        a.callx(r.expr, 0, CTX_ALL);
        a.when(x.kw_else, |a| {
            a.flag(k::F_LET_ELSE);
            a.adv();
            a.call(r.block_expr);
        });
    });
    a.exp(s.semi);
    a.close();
    a.ret();

    // macro statement: `path ! delim ;?`
    a.bind(mac_l);
    a.open(k::STMT_MACRO);
    a.when(s.attr_start, |a| a.call(r.attrs));
    a.call(r.path_segs_mod);
    a.exp(s.bang);
    a.open(k::DELIM);
    a.skipg();
    a.close();
    a.when(s.semi, |a| {
        a.flag(k::F_STMT_SEMI);
        a.adv();
    });
    a.close();
    a.ret();

    // expression statement
    a.bind(expr_l);
    a.open(k::STMT_EXPR);
    a.when(s.attr_start, |a| a.call(r.attrs));
    a.callx(r.expr, CTX_STMT, CTX_ALL);
    let (semi, end) = (a.label(), a.label());
    a.if_(s.semi, semi);
    // Without `;` the statement must be last, or end with a block-like expression.
    a.if_(s.eof, end);
    a.ifx(Look::BlkDone, 0, false, end);
    a.err();
    a.bind(semi);
    a.setk(k::STMT_SEMI);
    a.adv();
    a.bind(end);
    a.close();
    a.ret();
}

/// Entry rules: where a unit starts. Body units parse with `CTX_INLINE` (types and patterns parse their array
/// lengths and const arguments); chunk units resume a statement list, expression list, arm list or field list.
fn define_entries(a: &mut Asm, g: &G, _x: &ExprSets) {
    let s = &g.s;
    let r = &g.r;
    // A unit must consume all of its tokens.
    let finish = |a: &mut Asm| {
        let ok = a.label();
        a.if_(s.eof, ok);
        a.err();
        a.bind(ok);
        a.ret();
    };
    let entry = |a: &mut Asm, which: u32, name: &str, body: &dyn Fn(&mut Asm)| {
        let rule = a.rule();
        a.def(rule, name);
        let top = if which == ENTRY_BODY_BASE || which == ENTRY_STMTS { CTX_TOP } else { 0 };
        a.ctx(CTX_INLINE | top, CTX_INLINE | CTX_TOP);
        body(a);
        finish(a);
        a.entry(which, rule);
    };
    entry(a, ENTRY_BODY_BASE, "body_fn", &|a| a.call(r.block_expr));
    for (which, name) in
        [(ENTRY_BODY_BASE + 1, "body_init"), (ENTRY_BODY_BASE + 2, "body_len"), (ENTRY_BODY_BASE + 3, "body_discr")]
    {
        entry(a, which, name, &|a| a.callx(r.expr, 0, CTX_ALL));
    }
    entry(a, ENTRY_BODY_BASE + 4, "body_const_arg", &|a| a.call(r.const_arg_inline));
    // A statement list: a chunk of a block, or the output of a macro in statement position, which may be any size
    // (480 statements of one expansion ran out of the unit's instruction budget, `isa::unit_fuel`). A big one is cut
    // into chunks as a block's contents are (`CTX_TOP`: a list that cannot be cut is parsed here, not queued again).
    entry(a, ENTRY_STMTS, "chunk_stmts", &|a| {
        let done = a.label();
        a.splitbody(0, done);
        a.ctx(0, CTX_TOP);
        a.call(r.stmts);
        a.bind(done);
    });
    entry(a, ENTRY_ELEMS, "chunk_elems", &|a| a.call(r.elem_list));
    entry(a, ENTRY_ARMS, "chunk_arms", &|a| a.call(r.arms));
    entry(a, ENTRY_FIELDS, "chunk_fields", &|a| a.call(r.fields));
    entry(a, ENTRY_ELSE, "chunk_else", &|a| a.call(r.else_chain));
    // Fragments of macro expansion: a pattern and a type over their own token range.
    entry(a, ENTRY_PAT, "frag_pat", &|a| a.call(r.pat));
    entry(a, ENTRY_TYPE, "frag_type", &|a| a.call(r.ty));
}
