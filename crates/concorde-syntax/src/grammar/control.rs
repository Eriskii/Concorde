//! Control flow, `match` and closures: `if`, loops, `let` conditions, `return`/`break`/`continue`, arms and closure
//! expressions. Blocks, statements and the entry rules of body units are in `stmts.rs`.

use super::G;
use super::exprs::{CTX_ALL, CTX_RHS, ExprSets};
use crate::ast as k;
use crate::classes as c;
use crate::isa::*;
use crate::program::Asm;

pub fn define(a: &mut Asm, g: &G, x: &ExprSets) {
    define_control(a, g, x);
    define_match(a, g, x);
    define_closure(a, g, x);
}

fn define_control(a: &mut Asm, g: &G, x: &ExprSets) {
    let s = &g.s;
    let r = &g.r;
    // if: `if cond block (else if cond block)* (else block)?` as one node: (cond, block)+ [else block]
    a.def(r.if_expr, "if_expr");
    a.open(k::E_IF);
    a.adv();
    a.callx(r.expr, CTX_NOSTRUCT, CTX_ALL);
    a.call(r.block_expr);
    let (top, done, elif, plain_else) = (a.label(), a.label(), a.label(), a.label());
    a.bind(top);
    a.ifn(x.kw_else, done);
    a.splitbody(4, done);
    a.if_((x.kw_else, x.kw_if), elif);
    a.bind(plain_else);
    a.flag(k::F_HAS_ELSE);
    a.adv();
    a.call(r.block_expr);
    a.jmp(done);
    a.bind(elif);
    a.adv();
    a.adv();
    a.callx(r.expr, CTX_NOSTRUCT, CTX_ALL);
    a.call(r.block_expr);
    a.jmp(top);
    a.bind(done);
    a.close();
    a.ret();

    // else_chain: `else if cond block` / `else block` branches until the end of the unit (a chunk of an `if`).
    a.def(r.else_chain, "else_chain");
    let (top, done, elif, plain_else) = (a.label(), a.label(), a.label(), a.label());
    a.bind(top);
    a.if_(s.eof, done);
    a.if_((x.kw_else, x.kw_if), elif);
    a.bind(plain_else);
    a.flag(k::F_HAS_ELSE);
    a.adv();
    a.call(r.block_expr);
    a.jmp(top);
    a.bind(elif);
    a.adv();
    a.adv();
    a.callx(r.expr, CTX_NOSTRUCT, CTX_ALL);
    a.call(r.block_expr);
    a.jmp(top);
    a.bind(done);
    a.ret();

    a.def(r.loop_expr, "loop_expr");
    a.open(k::E_LOOP);
    a.call(r.loop_tail);
    a.close();
    a.ret();
    a.def(r.loop_tail, "loop_tail");
    a.adv();
    a.call(r.block_expr);
    a.ret();

    a.def(r.while_expr, "while_expr");
    a.open(k::E_WHILE);
    a.call(r.while_tail);
    a.close();
    a.ret();
    a.def(r.while_tail, "while_tail");
    a.adv();
    a.callx(r.expr, CTX_NOSTRUCT, CTX_ALL);
    a.call(r.block_expr);
    a.ret();

    a.def(r.for_expr, "for_expr");
    a.open(k::E_FOR);
    a.call(r.for_tail);
    a.close();
    a.ret();
    a.def(r.for_tail, "for_tail");
    a.adv();
    // `for await x in stream` (async_for_loop).
    let kw_await = a.s(&[c::KW_AWAIT]);
    a.when(kw_await, |a| {
        a.flag(k::F_FOR_AWAIT);
        a.adv();
    });
    a.call(r.pat);
    a.exp(x.kw_in);
    a.callx(r.expr, CTX_NOSTRUCT, CTX_ALL);
    a.call(r.block_expr);
    a.ret();

    // `let pat = scrutinee` (inside conditions; the scrutinee binds tighter than `&&`)
    a.def(r.let_expr, "let_expr");
    a.open(k::E_LET);
    a.adv();
    a.call(r.pat);
    a.exp(s.eq);
    a.callx(r.expr, 6, CTX_RHS);
    a.close();
    a.ret();

    // return / yield [expr]
    for (rule, kind, name) in [(r.return_expr, k::E_RETURN, "return_expr"), (r.yield_expr, k::E_YIELD, "yield_expr")] {
        a.def(rule, name);
        a.open(kind);
        a.adv();
        let none = a.label();
        a.ifx(Look::RangeRhs, x.expr_start, true, none);
        a.flag(k::F_HAS_VALUE);
        a.callx(r.expr, 0, CTX_RHS);
        a.bind(none);
        a.close();
        a.ret();
    }
    a.def(r.become_expr, "become_expr");
    a.open(k::E_BECOME);
    a.adv();
    a.flag(k::F_HAS_VALUE);
    a.callx(r.expr, 0, CTX_RHS);
    a.close();
    a.ret();
    // `do yeet [expr]`
    a.def(r.yeet_expr, "yeet_expr");
    a.open(k::E_YEET);
    a.adv();
    a.exp(s.ident);
    let none = a.label();
    a.ifx(Look::RangeRhs, x.expr_start, true, none);
    a.flag(k::F_HAS_VALUE);
    a.callx(r.expr, 0, CTX_RHS);
    a.bind(none);
    a.close();
    a.ret();

    // break ['label] [expr]
    a.def(r.break_expr, "break_expr");
    a.open(k::E_BREAK);
    a.adv();
    a.when(x.lifetime, |a| {
        a.flag(k::F_LABEL);
        a.leaf(k::LIFETIME);
    });
    let none = a.label();
    a.ifx(Look::RangeRhs, x.expr_start, true, none);
    a.flag(k::F_HAS_VALUE);
    a.callx(r.expr, 0, CTX_RHS);
    a.bind(none);
    a.close();
    a.ret();

    a.def(r.continue_expr, "continue_expr");
    a.open(k::E_CONTINUE);
    a.adv();
    a.when(x.lifetime, |a| {
        a.flag(k::F_LABEL);
        a.leaf(k::LIFETIME);
    });
    a.close();
    a.ret();
}

fn define_match(a: &mut Asm, g: &G, x: &ExprSets) {
    let s = &g.s;
    let r = &g.r;
    a.def(r.match_expr, "match_expr");
    a.open(k::E_MATCH);
    a.adv();
    a.callx(r.expr, CTX_NOSTRUCT, CTX_ALL);
    a.enter();
    a.call(r.inner_attrs);
    let split_done = a.label();
    a.splitbody(2, split_done);
    a.call(r.arms);
    a.bind(split_done);
    a.exit();
    a.close();
    a.ret();

    a.def(r.arms, "arms");
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    a.if_(s.eof, done);
    a.call(r.arm);
    a.jmp(top);
    a.bind(done);
    a.ret();

    a.def(r.arm, "arm");
    a.open(k::ARM);
    a.when(s.attr_start, |a| a.call(r.attrs));
    a.call(r.pat);
    a.when(x.kw_if, |a| {
        a.flag(k::F_HAS_GUARD);
        a.adv();
        a.callx(r.expr, 0, CTX_ALL);
    });
    a.exp(x.fatarrow);
    // Block-like expressions end the arm's expression as they end a statement, brace macros do not (rustc: `X =>
    // m! {} | Y` is a `|`, `X => if c {} | Y` a new arm).
    a.callx(r.expr, CTX_STMT | CTX_ARM, CTX_ALL);
    a.when(s.comma, |a| a.adv());
    a.close();
    a.ret();
}

fn define_closure(a: &mut Asm, g: &G, x: &ExprSets) {
    let s = &g.s;
    let r = &g.r;
    // closure_expr: `[for<..>] [static] [async] [move] |params| [-> ty] body`
    a.def(r.closure_expr, "closure_expr");
    a.open(k::E_CLOSURE);
    a.when(s.kw_for, |a| {
        a.flag(k::F_CL_BINDER);
        a.call(r.binder);
    });
    a.when(x.kw_const, |a| {
        a.flag(k::F_CONST);
        a.adv();
    });
    let kw_static = a.s(&[c::KW_STATIC]);
    a.when(kw_static, |a| {
        a.flag(k::F_CL_STATIC);
        a.adv();
    });
    a.when(x.kw_async, |a| {
        a.flag(k::F_ASYNC);
        a.adv();
    });
    a.when(x.kw_move, |a| {
        a.flag(k::F_MOVE);
        a.adv();
    });
    let kw_use = a.s(&[c::KW_USE]);
    a.when(kw_use, |a| {
        a.flag(k::F_CL_USE);
        a.adv();
    });
    // params
    let (empty, plist, body) = (a.label(), a.label(), a.label());
    a.if_((x.pipe, x.pipe), empty);
    a.bind(plist);
    a.exp(x.pipe);
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    a.if_(x.pipe, done);
    a.open(k::PARAM);
    a.when(s.attr_start, |a| a.call(r.attrs));
    a.call(r.pat_single);
    a.when(s.colon, |a| {
        a.flag(k::F_HAS_TY);
        a.adv();
        a.call(r.ty);
    });
    a.close();
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.exp(x.pipe);
    a.jmp(body);
    a.bind(empty);
    a.adv();
    a.adv();
    a.bind(body);
    let (plain, end) = (a.label(), a.label());
    a.ifn(s.arrow, plain);
    a.flag(k::F_CL_RET);
    a.adv();
    a.call(r.ty);
    a.call(r.block_expr);
    a.jmp(end);
    a.bind(plain);
    a.callx(r.expr, 0, CTX_RHS);
    a.bind(end);
    a.close();
    a.ret();
}
