//! Fragment entry points: macro output parsed over its own token range as an expression, pattern, type, statement
//! list or item list, with no wrapper tokens (`CpuOptions::file_entry`). Each fragment is one unit; the roots of the
//! arena are what the entry produces.

use concorde_lex::cpu::CpuLexer;
use concorde_syntax::ast::*;
use concorde_syntax::cpu::{CpuOptions, CpuParser, Pool, Tokens};
use concorde_syntax::grammar;
use concorde_syntax::isa::*;

/// Parses every `(text, entry)` as one unit and returns, per unit, the kinds of its root nodes and the errors.
fn parse(frags: &[(&str, u32)]) -> (Vec<Vec<u16>>, usize) {
    let (roots, _, errors) = parse_edition(frags, 2024);
    (roots, errors)
}

/// `parse` in an edition (`concorde_lex::mark_edition`); also every node's kind, in arena order.
fn parse_edition(frags: &[(&str, u32)], edition: u16) -> (Vec<Vec<u16>>, Vec<u16>, usize) {
    let mut bytes = vec![];
    let mut fs = vec![0u32];
    for (t, _) in frags {
        bytes.extend_from_slice(t.as_bytes());
        bytes.push(b'\n');
        fs.push(bytes.len() as u32);
    }
    let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
    let n = out.token_count();
    let iota: Vec<u32> = (0..n as u32).collect();
    let mut flags = out.flags().to_vec();
    concorde_lex::mark_edition(out.kind(), &mut flags, out.aux(), edition);
    let toks = Tokens { kind: out.kind(), flags: &flags, lo: &iota, aux: out.aux(), file_start: &out.file_token_start };
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let opts = CpuOptions { file_entry: frags.iter().map(|f| f.1).collect(), ..CpuOptions::exact() };
    let r = parser.parse(&Pool::new(1), &toks, &opts).unwrap();
    let a = &r.ast;
    let mut roots = vec![vec![]; frags.len()];
    let mut i = 0;
    while i < a.n_nodes {
        let f = out.file_token_start.partition_point(|&s| s <= a.tok_lo.as_slice()[i]) - 1;
        roots[f].push((a.head.as_slice()[i] & 0xFFFF) as u16);
        // A unit with an error can leave nodes of size 0 (or -1): step past them, never stand still.
        i = i.saturating_add((a.size.as_slice()[i] as usize).max(1));
    }
    let all = (0..a.n_nodes).map(|i| (a.head.as_slice()[i] & 0xFFFF) as u16).collect();
    (roots, all, r.errors.len())
}

#[test]
fn expression_pattern_type_statements_and_items_parse_without_wrappers() {
    let (roots, errors) = parse(&[
        ("a + b * 2", ENTRY_EXPR),
        ("x.foo(1, 2).bar", ENTRY_EXPR),
        ("Some(x) | None", ENTRY_PAT),
        ("&'a mut [u8; 4]", ENTRY_TYPE),
        ("Vec<Option<T>>", ENTRY_TYPE),
        ("let x = 1; x + 1", ENTRY_STMTS),
        ("fn f() {} struct S;", ENTRY_FILE),
    ]);
    assert_eq!(errors, 0);
    assert_eq!(roots[0], vec![E_BINARY]);
    assert_eq!(roots[1], vec![E_FIELD]);
    assert_eq!(roots[2], vec![PAT_OR]);
    assert_eq!(roots[3], vec![TY_REF]);
    assert_eq!(roots[4], vec![TY_PATH]);
    assert_eq!(roots[5], vec![STMT_LET, STMT_EXPR]);
    assert_eq!(roots[6], vec![FILE]);
}

#[test]
fn a_fragment_must_consume_all_its_tokens() {
    let (_, errors) = parse(&[("a + b c", ENTRY_EXPR), ("u8 u8", ENTRY_TYPE)]);
    assert!(errors > 0);
}

/// A range pattern whose bounds are paths, also global (`::A`) and qualified ones: one `PAT_RANGE` (tests/ui
/// `binding/pat-ranges.rs`; a global lower bound was taken for a lone path, and the `...` after it was a parse error
/// that left the body's arena inconsistent).
#[test]
fn range_patterns_with_path_bounds() {
    let (roots, errors) = parse(&[
        ("NUM1 ... m::NUM2", ENTRY_PAT),
        ("::NUM1 ... ::m::NUM2", ENTRY_PAT),
        ("::NUM1 ..= ::m::NUM2", ENTRY_PAT),
        ("::NUM1 ..", ENTRY_PAT),
        ("<T>::MIN ..= <T as Tr>::MAX", ENTRY_PAT),
        ("-13 ... -10", ENTRY_PAT),
        ("::A | ::B", ENTRY_PAT),
    ]);
    assert_eq!(errors, 0);
    for r in &roots[..6] {
        assert_eq!(r, &vec![PAT_RANGE]);
    }
    assert_eq!(roots[6], vec![PAT_OR]);
}

/// `type const NAME: T [= v];` (min_generic_const_args) is a `CONST` item flagged `F_TYPE_CONST`, at module level and
/// in traits and impls.
#[test]
fn type_const_items() {
    let src = "trait T { type const N: usize; type X; } impl T for S { type const N: usize = 3; type X = u8; } \
               type const M: u8 = 1; type A = u8;";
    let out = CpuLexer::new(1).lex_blocking(src.as_bytes(), &[0, src.len() as u32]).unwrap();
    let n = out.token_count();
    let iota: Vec<u32> = (0..n as u32).collect();
    let toks =
        Tokens { kind: out.kind(), flags: out.flags(), lo: &iota, aux: out.aux(), file_start: &out.file_token_start };
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let r = parser.parse(&Pool::new(1), &toks, &CpuOptions::exact()).unwrap();
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    let a = &r.ast;
    let items: Vec<(u16, bool)> = (0..a.n_nodes)
        .map(|i| a.head.as_slice()[i])
        .filter(|&h| matches!((h & 0xFFFF) as u16, CONST | TYPE_ALIAS))
        .map(|h| ((h & 0xFFFF) as u16, (h >> 16) & F_TYPE_CONST != 0))
        .collect();
    let want =
        [(CONST, true), (TYPE_ALIAS, false), (CONST, true), (TYPE_ALIAS, false), (CONST, true), (TYPE_ALIAS, false)];
    assert_eq!(items, want);
}

/// Contract clauses between a fn's signature and its body (contracts_internals) are skipped: no node, no error.
#[test]
fn contract_clauses_are_skipped() {
    let (roots, errors) = parse(&[
        ("fn f(x: u8) -> u8 contract_requires { x > 0 } contract_ensures { |r| *r > 1 } { x + 1 }", ENTRY_FILE),
        ("fn g<T>() where T: Copy contract_requires { true } {}", ENTRY_FILE),
        ("fn h() contract_ensures { |_| true } {}", ENTRY_FILE),
    ]);
    assert_eq!(errors, 0);
    assert!(roots.iter().all(|r| r == &vec![FILE]));
}

/// `x.match { arms }` (postfix_match) is the `E_MATCH` of `match x { arms }`, also chained.
#[test]
fn postfix_match() {
    let (roots, errors) = parse(&[
        ("1.match { 2 => Some(0), _ => None }", ENTRY_EXPR),
        ("a.b.match { _ => 1 }.match { _ => 2 }", ENTRY_EXPR),
        ("x.match { _ => 0 } + 1", ENTRY_EXPR),
    ]);
    assert_eq!(errors, 0);
    assert_eq!(roots[0], vec![E_MATCH]);
    assert_eq!(roots[1], vec![E_MATCH]);
    assert_eq!(roots[2], vec![E_BINARY]);
}

/// `x.yield` (postfix yield) is the `E_YIELD` of `yield x`; `unsafe static` in an `unsafe extern` block is a `STATIC`.
#[test]
fn postfix_yield_and_unsafe_extern_static() {
    let (roots, errors) = parse(&[
        ("x.yield", ENTRY_EXPR),
        ("unsafe extern \"C\" { unsafe static A: u8; safe static B: u8; }", ENTRY_FILE),
    ]);
    assert_eq!(errors, 0);
    assert_eq!(roots[0], vec![E_YIELD]);
    assert_eq!(roots[1], vec![FILE]);
}

/// Editions: in 2015 `async`, `await`, `dyn` and `try` are identifiers (`try!` is a macro, `x.await` a field) and
/// `dyn` starts a trait object in a type only when a bound follows (`dyn::f`, `dyn<T>` are paths); before 2024 `gen`
/// is an identifier. In 2024 the same `x.await` is an await and `try { }` a block.
#[test]
fn edition_keywords() {
    let frags = [
        (
            "{ let try = 1; let async = 2; let await = 3; let dyn = 4; try!(x); s.await; r#try!(y); try + dyn }",
            ENTRY_EXPR,
        ),
        ("fn try() {} fn async(dyn: u8) -> u8 { dyn } struct await;", ENTRY_FILE),
        ("&(dyn Tr + 'static)", ENTRY_TYPE),
        ("Box<dyn Fn(u8) -> u8 + Send>", ENTRY_TYPE),
        ("dyn::m::T", ENTRY_TYPE),
        ("f(a as &dyn Tr<A, B>, dyn::g(), dyn)", ENTRY_EXPR),
        ("{ let gen = 1; gen + 1 }", ENTRY_EXPR),
    ];
    let (roots, all, errors) = parse_edition(&frags, 2015);
    assert_eq!(errors, 0);
    assert_eq!(roots[0], vec![E_BLOCK]);
    assert!(!all.contains(&E_AWAIT) && !all.contains(&E_TRY));
    assert_eq!(roots[2], vec![TY_REF]);
    assert_eq!(all.iter().filter(|&&k| k == TY_DYN).count(), 3);
    assert_eq!(roots[4], vec![TY_PATH]);
    let (_, all18, errors18) = parse_edition(&frags[6..], 2018);
    assert_eq!(errors18, 0);
    assert!(all18.contains(&E_BINARY));
    let (roots24, all24, errors24) =
        parse_edition(&[("{ s.await; try { 1 } }", ENTRY_EXPR), ("&dyn Tr", ENTRY_TYPE)], 2024);
    assert_eq!(errors24, 0);
    assert!(all24.contains(&E_AWAIT));
    assert_eq!(roots24[1], vec![TY_REF]);
}

/// Fn delegation: `reuse path [as name] [{ target }]` is a `REUSE` (path `E_PATH`, rename `NAME`, target `FN_BODY`),
/// lists hold `REUSE_ITEM`s, `::*` is `F_REUSE_GLOB`, and `reuse impl Tr for T { target }` an `IMPL` with
/// `F_REUSE_IMPL` whose `ITEM_LIST` holds one glob `REUSE`; also as statements. `reuse` stays an identifier.
#[test]
fn fn_delegation() {
    let (roots, all, errors) = parse_edition(
        &[
            ("reuse a::f as g { self + 1 } reuse <F as Tr>::* { self.0 } reuse Tr::{a, b as c};", ENTRY_FILE),
            ("reuse impl Tr for W { self.0 } reuse impl<X> Tr for V<X>;", ENTRY_ITEMS),
            ("{ #[inline] reuse to::foo; let reuse = 1; reuse::m!(); reuse + 1 }", ENTRY_EXPR),
        ],
        2024,
    );
    assert_eq!(errors, 0);
    assert_eq!(roots[0], vec![FILE]);
    assert_eq!(roots[1], vec![IMPL, IMPL]);
    assert_eq!(roots[2], vec![E_BLOCK]);
    assert_eq!(all.iter().filter(|&&k| k == REUSE).count(), 6);
    assert_eq!(all.iter().filter(|&&k| k == REUSE_ITEM).count(), 2);
    assert_eq!(all.iter().filter(|&&k| k == NAME).count(), 2);
}

/// Ergonomic clones (`use ||` closures, `x.use`), pin ergonomics (`&pin mut T`, `&pin const x`), `for await`,
/// return-type notation, and a brace macro call that does not end a match arm's expression.
#[test]
fn closures_pins_for_await_rtn_arms() {
    let (roots, all, errors) = parse_edition(
        &[
            ("use |a| a.use", ENTRY_EXPR),
            ("&pin mut x", ENTRY_EXPR),
            ("&'a pin const T", ENTRY_TYPE),
            ("&pin", ENTRY_EXPR),
            ("for await x in s {}", ENTRY_EXPR),
            ("impl Tr<foo(..): Send>", ENTRY_TYPE),
            ("match x { X if false => unit! {} | X, X if false => if true {} | X if false => {} X => {} }", ENTRY_EXPR),
            // In statement position a brace macro call does end the statement: `|x| x` is a closure.
            ("{ unit! {} |x| x }", ENTRY_EXPR),
        ],
        2024,
    );
    assert_eq!(errors, 0);
    assert_eq!(roots[0], vec![E_CLOSURE]);
    assert!(all.contains(&E_USE));
    assert_eq!(roots[1], vec![E_REF]);
    assert_eq!(roots[2], vec![TY_REF]);
    assert_eq!(roots[4], vec![E_FOR]);
    assert!(all.contains(&ASSOC_BINDING));
    // Four arms: `unit! {} | X` is one expression, `if true {} | X if false => {}` starts the next arm.
    assert_eq!(all.iter().filter(|&&k| k == ARM).count(), 4);
    assert!(all.contains(&E_BINARY));
    assert!(all.contains(&STMT_MACRO) && all.contains(&E_CLOSURE));
}

/// Malformed input ends with a parse error (and the arena walk above ends): after a statement-position brace macro
/// call, `| X }` is a closure whose parameter list never closes. (This input once made the test's walk loop on a
/// node of size 0 left by the failed unit.)
#[test]
fn malformed_closure_after_brace_macro_is_an_error() {
    let (_, _, errors) = parse_edition(&[("{ unit! {} | X }", ENTRY_EXPR), ("x.use.", ENTRY_EXPR)], 2024);
    assert_eq!(errors, 2);
}

/// A statement list of any size parses as one fragment (its unit is cut into chunks): every statement is a root.
#[test]
fn big_statement_list_fragment() {
    let step = "s = s.wrapping_add(id(x) + 1); b = b ^ (id(x as u8) < 7) as u8; w = w + id(x as u16) as u32 * 3; \
                x = id(x) + 1;";
    let big: String = (0..480).map(|_| step).collect();
    let (roots, _, errors) = parse_edition(&[(&big, ENTRY_STMTS)], 2024);
    assert_eq!(errors, 0);
    assert_eq!(roots[0].len(), 4 * 480);
    assert!(roots[0].iter().all(|&k| k == STMT_SEMI));
}
