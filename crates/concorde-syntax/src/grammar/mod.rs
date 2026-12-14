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

/// Named class sets used all over the grammar.
pub struct Sets {
    pub eof: Set,
    pub comma: Set,
    pub semi: Set,
    pub colon: Set,
    pub eq: Set,
    pub lt: Set,
    pub gt: Set,
    pub lbrace: Set,
    pub lparen: Set,
    pub lbrack: Set,
    pub bang: Set,
    pub plus: Set,
    pub cc: Set,
    pub arrow: Set,
    pub amp: Set,
    pub hash: Set,
    pub pipe: Set,
    pub at: Set,
    pub minus: Set,
    pub ident: Set,
    pub name_us: Set,
    pub pathseg: Set,
    pub any: Set,
    pub lifetime: Set,
    pub kw_mut: Set,
    pub kw_const: Set,
    pub kw_where: Set,
    pub kw_for: Set,
    pub kw_as: Set,
    pub kw_pub: Set,
    pub doc_outer: Set,
    pub attr_start: Set,
    pub literal: Set,
    pub const_arg_start: Set,
    pub range_ops: Set,
    pub where_end: Set,
    pub simple_follow: Set,
    pub bound_start: Set,
    pub fn_start: Set,
    pub bang_only: Set,
    pub lparen_only: Set,
    pub lbrace_only: Set,
}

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
            c::LIFETIME,
            c::QUESTION,
            c::TILDE,
            c::KW_FOR,
            c::LPAREN,
            c::LBRACK,
            c::KW_CONST,
            c::KW_ASYNC,
            c::BANG,
            c::KW_USE,
            c::COLONCOLON,
        ]);
        Sets {
            eof: a.s(&[c::EOF]),
            comma: a.s(&[c::COMMA]),
            semi: a.s(&[c::SEMI]),
            colon: a.s(&[c::COLON]),
            eq: a.s(&[c::EQ]),
            lt: a.s(&[c::LT]),
            gt: a.s(&[c::GT]),
            lbrace: a.s(&[c::LBRACE]),
            lparen: a.s(&[c::LPAREN]),
            lbrack: a.s(&[c::LBRACK]),
            bang: a.s(&[c::BANG]),
            plus: a.s(&[c::PLUS]),
            cc: a.s(&[c::COLONCOLON]),
            arrow: a.s(&[c::ARROW]),
            amp: a.s(&[c::AMP]),
            hash: a.s(&[c::HASH]),
            pipe: a.s(&[c::PIPE]),
            at: a.s(&[c::AT]),
            minus: a.s(&[c::MINUS]),
            ident: a.s(&ident_like_classes()),
            name_us: a.s(&name_us),
            pathseg: a.s(&path_segment_classes()),
            any: SET_ANY,
            lifetime: a.s(&[c::LIFETIME]),
            kw_mut: a.s(&[c::KW_MUT]),
            kw_const: a.s(&[c::KW_CONST]),
            kw_where: a.s(&[c::KW_WHERE]),
            kw_for: a.s(&[c::KW_FOR]),
            kw_as: a.s(&[c::KW_AS]),
            kw_pub: a.s(&[c::KW_PUB]),
            doc_outer: a.s(&[c::DOC_OUTER]),
            attr_start: a.s(&[c::HASH, c::DOC_OUTER]),
            literal: a.s(&literal),
            const_arg_start: a.s(&const_arg_start),
            range_ops: SET_RANGE_OPS,
            where_end: a.s(&[c::LBRACE, c::SEMI, c::EQ, c::EOF]),
            simple_follow: a.s(&simple_follow),
            bound_start: a.s(&bound_start),
            fn_start: a.s(&[c::KW_FN, c::KW_UNSAFE, c::KW_EXTERN]),
            bang_only: a.s(&[c::BANG]),
            lparen_only: a.s(&[c::LPAREN]),
            lbrace_only: a.s(&[c::LBRACE]),
        }
    }
}

/// Every rule, declared up front so rules can refer to each other.
pub struct Rules {
    pub unit_file: Rule,
    pub unit_items: Rule,
    pub item: Rule,
    pub item_list_body: Rule,
    pub attrs: Rule,
    pub inner_attrs: Rule,
    pub vis: Rule,
    pub abi: Rule,
    pub generics: Rule,
    pub gparams: Rule,
    pub binder: Rule,
    pub where_clause: Rule,
    pub bounds: Rule,
    pub bound: Rule,
    pub ty: Rule,
    pub ty_no_plus: Rule,
    pub path_segs_ty: Rule,
    pub path_seg_ty: Rule,
    pub path_segs_mod: Rule,
    pub path_seg_mod: Rule,
    pub generic_args: Rule,
    pub assoc_binding: Rule,
    pub const_arg: Rule,
    pub params: Rule,
    pub param: Rule,
    pub fields_named: Rule,
    pub fields_tuple: Rule,
    pub variant: Rule,
    pub use_tree: Rule,
    pub pat: Rule,
    pub pat_single: Rule,
    pub pat_path: Rule,
    // Phase 2: expressions, statements, blocks.
    pub expr: Rule,
    pub unary: Rule,
    pub postfix: Rule,
    pub path_expr: Rule,
    pub fields: Rule,
    pub field_init: Rule,
    pub elem: Rule,
    pub elem_list: Rule,
    pub call_args: Rule,
    pub block_expr: Rule,
    pub block_body: Rule,
    pub qual_block: Rule,
    pub labeled: Rule,
    pub stmts: Rule,
    pub stmt: Rule,
    pub if_expr: Rule,
    pub else_chain: Rule,
    pub match_expr: Rule,
    pub arms: Rule,
    pub arm: Rule,
    pub loop_expr: Rule,
    pub loop_tail: Rule,
    pub while_expr: Rule,
    pub while_tail: Rule,
    pub for_expr: Rule,
    pub for_tail: Rule,
    pub let_expr: Rule,
    pub return_expr: Rule,
    pub yield_expr: Rule,
    pub become_expr: Rule,
    pub yeet_expr: Rule,
    pub break_expr: Rule,
    pub continue_expr: Rule,
    pub closure_expr: Rule,
    pub const_arg_inline: Rule,
    pub reuse_impl_head: Rule,
}

pub struct G {
    pub s: Sets,
    pub r: Rules,
}

fn declare(a: &mut Asm) -> Rules {
    Rules {
        unit_file: a.rule(),
        unit_items: a.rule(),
        item: a.rule(),
        item_list_body: a.rule(),
        attrs: a.rule(),
        inner_attrs: a.rule(),
        vis: a.rule(),
        abi: a.rule(),
        generics: a.rule(),
        gparams: a.rule(),
        binder: a.rule(),
        where_clause: a.rule(),
        bounds: a.rule(),
        bound: a.rule(),
        ty: a.rule(),
        ty_no_plus: a.rule(),
        path_segs_ty: a.rule(),
        path_seg_ty: a.rule(),
        path_segs_mod: a.rule(),
        path_seg_mod: a.rule(),
        generic_args: a.rule(),
        assoc_binding: a.rule(),
        const_arg: a.rule(),
        params: a.rule(),
        param: a.rule(),
        fields_named: a.rule(),
        fields_tuple: a.rule(),
        variant: a.rule(),
        use_tree: a.rule(),
        pat: a.rule(),
        pat_single: a.rule(),
        pat_path: a.rule(),
        expr: a.rule(),
        unary: a.rule(),
        postfix: a.rule(),
        path_expr: a.rule(),
        fields: a.rule(),
        field_init: a.rule(),
        elem: a.rule(),
        elem_list: a.rule(),
        call_args: a.rule(),
        block_expr: a.rule(),
        block_body: a.rule(),
        qual_block: a.rule(),
        labeled: a.rule(),
        stmts: a.rule(),
        stmt: a.rule(),
        if_expr: a.rule(),
        else_chain: a.rule(),
        match_expr: a.rule(),
        arms: a.rule(),
        arm: a.rule(),
        loop_expr: a.rule(),
        loop_tail: a.rule(),
        while_expr: a.rule(),
        while_tail: a.rule(),
        for_expr: a.rule(),
        for_tail: a.rule(),
        let_expr: a.rule(),
        return_expr: a.rule(),
        yield_expr: a.rule(),
        become_expr: a.rule(),
        yeet_expr: a.rule(),
        break_expr: a.rule(),
        continue_expr: a.rule(),
        closure_expr: a.rule(),
        const_arg_inline: a.rule(),
        reuse_impl_head: a.rule(),
    }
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
