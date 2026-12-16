//! Expressions: the operator loop, prefix operators, primaries, postfix chains, paths, literals, struct literals,
//! tuples, arrays and call arguments. Control flow and blocks are in `stmts.rs`.
//!
//! Conventions: `expr` parses one expression honoring the context register (`CTX_MINP_MASK`: lowest binary
//! binding power it may consume, `CTX_NOSTRUCT`, `CTX_STMT`). A node whose first child is only known after parsing
//! it (binary operators, postfix operations) is opened with `wrap` after its first child was completed.
//! Callers pick the context with `callx`: `FREE` = no restrictions (inside any delimiter), `NOSTRUCT` for `if`,
//! `while`, `match` and `for` heads, `STMT` for statements and match arm bodies.

use super::{G, primary};
use crate::ast as k;
use crate::classes as c;
use crate::isa::*;
use crate::program::{Asm, Label, Set, path_segment_classes};

/// Context bits `callx` replaces: everything except `CTX_INLINE`.
pub const CTX_ALL: u16 = CTX_MINP_MASK | CTX_NOSTRUCT | CTX_STMT | CTX_ARM;
/// Minimum binding power and statement position (the right operand of a binary operator).
pub const CTX_RHS: u16 = CTX_MINP_MASK | CTX_STMT;

/// Sets shared by the expression and statement rules.
pub struct ExprSets {
    pub expr_start: Set,
    pub kw_else: Set,
    pub kw_if: Set,
    pub kw_in: Set,
    pub kw_move: Set,
    pub kw_mut: Set,
    pub kw_const: Set,
    pub kw_async: Set,
    pub pipe: Set,
    pub lifetime: Set,
    pub fatarrow: Set,
}

impl ExprSets {
    pub fn new(a: &mut Asm) -> ExprSets {
        let mut start = path_segment_classes();
        start.extend(c::LIT_INT..=c::LIT_OTHER);
        start.extend([
            c::LPAREN,
            c::LBRACK,
            c::LBRACE,
            c::PIPE,
            c::MINUS,
            c::BANG,
            c::STAR,
            c::AMP,
            c::DOTDOT,
            c::DOTDOTEQ,
            c::LT,
            c::COLONCOLON,
            c::LIFETIME,
            c::HASH,
            c::KW_IF,
            c::KW_MATCH,
            c::KW_LOOP,
            c::KW_WHILE,
            c::KW_FOR,
            c::KW_UNSAFE,
            c::KW_RETURN,
            c::KW_BREAK,
            c::KW_CONTINUE,
            c::KW_MOVE,
            c::KW_ASYNC,
            c::KW_STATIC,
            c::KW_CONST,
            c::KW_LET,
            c::KW_TRUE,
            c::KW_FALSE,
            c::KW_YIELD,
            c::KW_BECOME,
            c::KW_DO,
            c::KW_GEN,
            c::KW_TRY,
            c::UNDERSCORE,
        ]);
        ExprSets {
            expr_start: a.s(&start),
            kw_else: a.s(&[c::KW_ELSE]),
            kw_if: a.s(&[c::KW_IF]),
            kw_in: a.s(&[c::KW_IN]),
            kw_move: a.s(&[c::KW_MOVE]),
            kw_mut: a.s(&[c::KW_MUT]),
            kw_const: a.s(&[c::KW_CONST]),
            kw_async: a.s(&[c::KW_ASYNC]),
            pipe: a.s(&[c::PIPE]),
            lifetime: a.s(&[c::LIFETIME]),
            fatarrow: a.s(&[c::FATARROW]),
        }
    }
}

pub fn define(a: &mut Asm, g: &G, x: &ExprSets) {
    define_expr(a, g, x);
    let postfix_table = primary::define_postfix(a, g, x);
    define_unary(a, g, x, postfix_table);
    primary::define_paths(a, g, x);
    primary::define_lists(a, g, x);
}

/// `expr`: an operand, then binary operators while their binding power allows.
fn define_expr(a: &mut Asm, g: &G, x: &ExprSets) {
    let r = &g.r;
    a.def(r.expr, "expr");
    a.call(r.unary);
    let (top, close, cast, range, exit) = (a.label(), a.label(), a.label(), a.label(), a.label());
    a.bind(top);
    a.binop(exit, cast, range, r.expr);
    a.bind(close);
    a.close();
    a.jmp(top);
    // `x as T` (`ty_no_plus` so `x as usize + 1` stays `(x as usize) + 1`, while `x as Box<Any + 'static>` still parses)
    a.bind(cast);
    a.call(r.ty_no_plus);
    a.jmp(close);
    // `lo..`, `lo..hi`, `lo..=hi`: the right side binds above ranges.
    a.bind(range);
    a.ifx(Look::RangeRhs, x.expr_start, true, close);
    a.flag(k::F_RANGE_HI);
    a.callx(r.expr, 4, CTX_RHS);
    a.jmp(close);
    a.bind(exit);
    a.ret();
}

/// `unary`: prefix operators and primary expressions (with their postfix chains).
fn define_unary(a: &mut Asm, g: &G, x: &ExprSets, postfix_table: u16) {
    let s = &g.s;
    let r = &g.r;
    a.def(r.unary, "unary");
    let ls: Vec<Label> = (0..40).map(|_| a.label()).collect();
    let [
        neg,
        not,
        deref,
        refl,
        prange,
        closure,
        async_l,
        const_l,
        unsafe_l,
        gen_l,
        try_l,
        for_l,
        if_l,
        match_l,
        loop_l,
        while_l,
        block_l,
        label_l,
        ret_l,
        break_l,
        cont_l,
        yield_l,
        become_l,
        do_l,
        let_l,
        lit,
        paren,
        array,
        hash,
        under,
        path,
        err,
        use_l,
        ..,
    ] = ls[..]
    else {
        unreachable!()
    };
    let lits: Vec<u8> = (c::LIT_INT..=c::LIT_OTHER).chain([c::KW_TRUE, c::KW_FALSE]).collect();
    let paths: Vec<u8> = path_segment_classes().into_iter().chain([c::COLONCOLON, c::LT]).collect();
    a.switch(
        &[
            (&paths, path),
            (&lits, lit),
            (&[c::MINUS], neg),
            (&[c::BANG], not),
            (&[c::STAR], deref),
            (&[c::AMP], refl),
            (&[c::DOTDOT, c::DOTDOTEQ], prange),
            (&[c::PIPE, c::KW_MOVE, c::KW_STATIC], closure),
            (&[c::KW_USE], use_l),
            (&[c::KW_ASYNC], async_l),
            (&[c::KW_CONST], const_l),
            (&[c::KW_UNSAFE], unsafe_l),
            (&[c::KW_GEN], gen_l),
            (&[c::KW_TRY], try_l),
            (&[c::KW_FOR], for_l),
            (&[c::KW_IF], if_l),
            (&[c::KW_MATCH], match_l),
            (&[c::KW_LOOP], loop_l),
            (&[c::KW_WHILE], while_l),
            (&[c::LBRACE], block_l),
            (&[c::LIFETIME], label_l),
            (&[c::KW_RETURN], ret_l),
            (&[c::KW_BREAK], break_l),
            (&[c::KW_CONTINUE], cont_l),
            (&[c::KW_YIELD], yield_l),
            (&[c::KW_BECOME], become_l),
            (&[c::KW_DO], do_l),
            (&[c::KW_LET], let_l),
            (&[c::LPAREN], paren),
            (&[c::LBRACK], array),
            (&[c::HASH], hash),
            (&[c::UNDERSCORE], under),
        ],
        err,
    );
    a.bind(err);
    a.err();

    // Prefix operators: the operand is a unary expression (postfix binds tighter, `as` and binary operators looser).
    for (l, op) in [(neg, k::U_NEG), (not, k::U_NOT), (deref, k::U_DEREF)] {
        a.bind(l);
        a.open(k::E_UNARY);
        a.flag(op);
        a.adv();
        a.call(r.unary);
        a.close();
        a.blkclear();
        a.ret();
    }
    a.bind(refl);
    {
        a.open(k::E_REF);
        a.adv();
        let (raw, plain, body, pin, raw_kw) = (a.label(), a.label(), a.label(), a.label(), a.label());
        let raw_s = a.s(&[c::RAW]);
        let raw_next = a.s(&[c::KW_CONST, c::KW_MUT]);
        let pin_s = a.s(&[c::PIN]);
        a.if_((raw_s, raw_next), raw);
        a.if_((pin_s, raw_next), pin);
        a.bind(plain);
        a.when(x.kw_mut, |a| {
            a.flag(k::F_REF_MUT);
            a.adv();
        });
        a.jmp(body);
        // `&pin mut x` / `&pin const x` (pin_ergonomics).
        a.bind(pin);
        a.flag(k::F_REF_PIN);
        a.jmp(raw_kw);
        a.bind(raw);
        a.flag(k::F_REF_RAW);
        a.bind(raw_kw);
        a.adv();
        a.when(x.kw_mut, |a| a.flag(k::F_REF_MUT));
        a.adv();
        a.bind(body);
        a.call(r.unary);
        a.close();
        a.blkclear();
        a.ret();
    }
    // Prefix range `..`, `..=`, `..hi`.
    a.bind(prange);
    a.open(k::E_RANGE);
    let dotdoteq = a.s(&[c::DOTDOTEQ]);
    a.when(dotdoteq, |a| a.flag(k::F_RANGE_INCL));
    a.adv();
    let no_rhs = a.label();
    a.ifx(Look::RangeRhs, x.expr_start, true, no_rhs);
    a.flag(k::F_RANGE_HI);
    a.callx(r.expr, 4, CTX_RHS);
    a.bind(no_rhs);
    a.close();
    a.blkclear();
    a.ret();

    // Block-like expressions end a statement: remember where, then allow `.` and `?` after them.
    for (l, rule) in [
        (if_l, r.if_expr),
        (match_l, r.match_expr),
        (loop_l, r.loop_expr),
        (while_l, r.while_expr),
        (block_l, r.block_expr),
        (label_l, r.labeled),
        (unsafe_l, r.qual_block),
        (try_l, r.qual_block),
    ] {
        a.bind(l);
        a.call(rule);
        a.blkmark();
        a.switch_again(postfix_table);
    }
    let (qual, not_gen) = (a.label(), a.label());
    // `const { }` is a block, `const |x| ..` / `const move |x| ..` a closure.
    let kw_const = a.s(&[c::KW_CONST]);
    a.bind(const_l);
    a.if_((kw_const, s.lbrace), qual);
    a.jmp(closure);
    let (kw_async, kw_gen) = (a.s(&[c::KW_ASYNC]), a.s(&[c::KW_GEN]));
    a.bind(async_l);
    a.if_((kw_async, s.lbrace), qual);
    a.if_((kw_async, x.kw_move, s.lbrace), qual);
    a.if_((kw_async, kw_gen), qual);
    a.jmp(closure);
    a.bind(gen_l);
    a.if_((kw_gen, s.lbrace), qual);
    a.if_((kw_gen, x.kw_move), qual);
    a.if_((kw_gen, kw_async), qual);
    a.jmp(not_gen);
    a.bind(qual);
    a.call(r.qual_block);
    a.blkmark();
    a.switch_again(postfix_table);
    a.bind(not_gen);
    a.jmp(path);
    // `use || ..`, `use |x| ..` (ergonomic_clones).
    let kw_use = a.s(&[c::KW_USE]);
    a.bind(use_l);
    a.if_((kw_use, x.pipe), closure);
    a.jmp(err);
    let kw_for = a.s(&[c::KW_FOR]);
    a.bind(for_l);
    a.if_((kw_for, s.lt), closure);
    a.call(r.for_expr);
    a.blkmark();
    a.switch_again(postfix_table);
    a.bind(closure);
    a.call(r.closure_expr);
    a.blkclear();
    a.switch_again(postfix_table);
    for (l, rule) in [
        (ret_l, r.return_expr),
        (break_l, r.break_expr),
        (cont_l, r.continue_expr),
        (yield_l, r.yield_expr),
        (become_l, r.become_expr),
        (do_l, r.yeet_expr),
        (let_l, r.let_expr),
    ] {
        a.bind(l);
        a.call(rule);
        a.ret();
    }

    // Literals and `true`/`false`.
    a.bind(lit);
    a.leafpos(k::E_LIT);
    a.switch_again(postfix_table);
    a.bind(under);
    a.leaf(k::E_INFER);
    a.switch_again(postfix_table);

    // Parenthesized / tuple.
    a.bind(paren);
    a.open(k::E_TUPLE);
    a.enter();
    let (end, tup, par) = (a.label(), a.label(), a.label());
    a.if_(s.eof, end);
    a.call(r.elem);
    a.if_(s.comma, tup);
    a.jmp(par);
    a.bind(tup);
    a.adv();
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    a.if_(s.eof, done);
    a.call(r.elem);
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.jmp(end);
    a.bind(par);
    a.setk(k::E_PAREN);
    a.bind(end);
    a.exit();
    a.close();
    a.switch_again(postfix_table);

    // Array / repeat.
    a.bind(array);
    a.open(k::E_ARRAY);
    a.enter();
    let (end, rep, split_done) = (a.label(), a.label(), a.label());
    a.splitbody(1, split_done);
    a.if_(s.eof, end);
    a.call(r.elem);
    a.if_(s.semi, rep);
    a.when(s.comma, |a| a.adv());
    a.call(r.elem_list);
    a.jmp(end);
    a.bind(rep);
    a.setk(k::E_REPEAT);
    a.adv();
    a.callx(r.expr, 0, CTX_ALL);
    a.jmp(end);
    a.bind(split_done);
    a.bind(end);
    a.exit();
    a.close();
    a.switch_again(postfix_table);

    // Attributes before an expression are sibling leaves; `builtin #` is a keyword-like form (checked by `path`).
    a.bind(hash);
    a.call(r.attrs);
    a.jmp(r.unary);

    primary::define_path_primary(a, g, x, path, postfix_table);
}
