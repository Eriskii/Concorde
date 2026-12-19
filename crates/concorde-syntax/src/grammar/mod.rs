//! The grammar as parser machine code. Phase 1: items, attributes, visibility, generics, where clauses, types,
//! patterns and function signatures; function bodies, initializers, array lengths and discriminants are opaque
//! token ranges. Phase 2 (`exprs`, `stmts`): the expressions and statements those ranges contain (see `AST.md`).
//!
//! Conventions every rule follows:
//! - Rules are entered with the machine positioned at the first token of the construct and leave it after the last.
//! - A node is opened *before* its attributes so attributes become its first children; when the node's kind is only
//!   known later, it is opened with a placeholder kind and fixed with `setk`.
//! - Every node covers at least one token.
//! - `flag`/`setk`/`paytok` act on the innermost open node, wherever in the call tree they execute.

mod bounds;
mod control;
mod exprs;
mod fields;
mod items;
mod misc;
mod pat_parts;
mod pats;
mod primary;
mod stmts;
mod type_forms;
mod types;

use crate::classes as c;
use crate::isa::*;
use crate::program::{Asm, Program, Rule, Set, ident_like_classes, path_segment_classes};

macro_rules! def_sets {
    ($($field:ident),* $(,)?) => {
        /// Named class sets used all over the grammar.
        pub struct Sets { $(pub $field: Set,)* }
    };
}

macro_rules! def_rules {
    ($($field:ident),* $(,)?) => {
        /// Every rule, declared up front so rules can refer to each other.
        pub struct Rules { $(pub $field: Rule,)* }
        fn declare(a: &mut Asm) -> Rules { Rules { $($field: a.rule(),)* } }
    };
}

def_sets!(
    eof, comma, semi, colon, eq, lt, gt, lbrace, lparen, lbrack, bang, plus, cc, arrow, amp, hash, pipe, at, minus,
    ident, name_us, pathseg, any, lifetime, kw_mut, kw_const, kw_where, kw_for, kw_as, kw_pub, doc_outer, attr_start,
    literal, const_arg_start, range_ops, where_end, simple_follow, bound_start, fn_start, bang_only, lparen_only,
    lbrace_only,
);

impl Sets {
    fn new(a: &mut Asm) -> Sets {
        let literal: Vec<u8> = (c::LIT_INT..=c::LIT_OTHER).collect();
        let mut const_arg_start = literal.clone();
        const_arg_start.extend([c::MINUS, c::LBRACE, c::KW_TRUE, c::KW_FALSE]);
        let mut name_us = ident_like_classes();
        name_us.push(c::UNDERSCORE);
        let cont = [c::LT, c::LPAREN, c::COLONCOLON, c::BANG];
        let simple_follow: Vec<u8> = (0..c::N_CLASSES as u8).filter(|x| !cont.contains(x)).collect();
        let mut bound_start = path_segment_classes();
        bound_start.extend([
            c::LIFETIME, c::QUESTION, c::TILDE, c::KW_FOR, c::LPAREN, c::LBRACK,
            c::KW_CONST, c::KW_ASYNC, c::BANG, c::KW_USE, c::COLONCOLON,
        ]);
        Sets {
            eof: a.s(&[c::EOF]), comma: a.s(&[c::COMMA]), semi: a.s(&[c::SEMI]), colon: a.s(&[c::COLON]),
            eq: a.s(&[c::EQ]), lt: a.s(&[c::LT]), gt: a.s(&[c::GT]), lbrace: a.s(&[c::LBRACE]),
            lparen: a.s(&[c::LPAREN]), lbrack: a.s(&[c::LBRACK]), bang: a.s(&[c::BANG]), plus: a.s(&[c::PLUS]),
            cc: a.s(&[c::COLONCOLON]), arrow: a.s(&[c::ARROW]), amp: a.s(&[c::AMP]), hash: a.s(&[c::HASH]),
            pipe: a.s(&[c::PIPE]), at: a.s(&[c::AT]), minus: a.s(&[c::MINUS]),
            ident: a.s(&ident_like_classes()), name_us: a.s(&name_us), pathseg: a.s(&path_segment_classes()),
            any: SET_ANY, lifetime: a.s(&[c::LIFETIME]), kw_mut: a.s(&[c::KW_MUT]), kw_const: a.s(&[c::KW_CONST]),
            kw_where: a.s(&[c::KW_WHERE]), kw_for: a.s(&[c::KW_FOR]), kw_as: a.s(&[c::KW_AS]),
            kw_pub: a.s(&[c::KW_PUB]), doc_outer: a.s(&[c::DOC_OUTER]),
            attr_start: a.s(&[c::HASH, c::DOC_OUTER]), literal: a.s(&literal),
            const_arg_start: a.s(&const_arg_start), range_ops: SET_RANGE_OPS,
            where_end: a.s(&[c::LBRACE, c::SEMI, c::EQ, c::EOF]), simple_follow: a.s(&simple_follow),
            bound_start: a.s(&bound_start), fn_start: a.s(&[c::KW_FN, c::KW_UNSAFE, c::KW_EXTERN]),
            bang_only: a.s(&[c::BANG]), lparen_only: a.s(&[c::LPAREN]), lbrace_only: a.s(&[c::LBRACE]),
        }
    }
}

def_rules!(
    unit_file, unit_items, item, item_list_body, attrs, inner_attrs, vis, abi, generics, gparams, binder,
    where_clause, bounds, bound, ty, ty_no_plus, path_segs_ty, path_seg_ty, path_segs_mod, path_seg_mod,
    generic_args, assoc_binding, const_arg, params, param, fields_named, fields_tuple, variant, use_tree,
    pat, pat_single, pat_path,
    // Phase 2: expressions, statements, blocks.
    expr, unary, postfix, path_expr, fields, field_init, elem, elem_list, call_args, block_expr, block_body,
    qual_block, labeled, stmts, stmt, if_expr, else_chain, match_expr, arms, arm, loop_expr, loop_tail,
    while_expr, while_tail, for_expr, for_tail, let_expr, return_expr, yield_expr, become_expr, yeet_expr,
    break_expr, continue_expr, closure_expr, const_arg_inline, reuse_impl_head,
);

pub struct G {
    pub s: Sets,
    pub r: Rules,
}

/// Parenthesized `(elem)` (`paren_k`) or tuple `()` / `(a, b, ...)` (`tuple_k`).
pub(super) fn tuple_or_paren(a: &mut Asm, g: &G, tuple_k: u16, paren_k: u16, elem: Rule) {
    let s = &g.s;
    a.open(tuple_k);
    a.enter();
    let (end, tup, paren) = (a.label(), a.label(), a.label());
    a.if_(s.eof, end);
    a.call(elem);
    a.if_(s.comma, tup);
    a.jmp(paren);
    a.bind(tup);
    a.adv();
    let (top, done) = (a.label(), a.label());
    a.bind(top);
    a.if_(s.eof, done);
    a.call(elem);
    a.ifn(s.comma, done);
    a.adv();
    a.jmp(top);
    a.bind(done);
    a.jmp(end);
    a.bind(paren);
    a.setk(paren_k);
    a.bind(end);
    a.exit();
    a.close();
}

/// Assembles the whole grammar.
pub fn build() -> Result<Program, String> {
    let mut a = Asm::new();
    let r = declare(&mut a);
    let s = Sets::new(&mut a);
    let g = G { s, r };
    items::define(&mut a, &g);
    fields::define(&mut a, &g);
    bounds::define(&mut a, &g);
    misc::define(&mut a, &g);
    types::define(&mut a, &g);
    pats::define(&mut a, &g);
    let x = exprs::ExprSets::new(&mut a);
    exprs::define(&mut a, &g, &x);
    stmts::define(&mut a, &g, &x);
    a.entry(ENTRY_FILE, g.r.unit_file);
    a.entry(ENTRY_ITEMS, g.r.unit_items);
    a.finish()
}
