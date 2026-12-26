//! Body parsing: structural checks and snippets (the syn comparison is in `oracle.rs`).

mod support;

use concorde_gpu::MetalContext;
use concorde_syntax::parse::{ParseLimits, ParseResult, Parser};
use concorde_syntax::tree;
use support::dump::{Flat, dump_all};
use support::{Corpus, Uploaded};

fn setup() -> (MetalContext, Parser) {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let parser = Parser::new(&ctx).unwrap();
    (ctx, parser)
}

pub fn parse_full(ctx: &MetalContext, parser: &Parser, src: &str) -> (Corpus, ParseResult) {
    let corpus = Corpus::from_str(src);
    let up = Uploaded::new(ctx, &corpus);
    let batch = ctx.begin_batch().unwrap();
    let trees = tree::encode_token_trees(ctx, &batch, &up.input()).unwrap();
    batch.commit_and_wait().unwrap();
    let lim = ParseLimits::for_tokens(corpus.n_tokens(), corpus.n_files());
    let res = parser.parse(ctx, &trees, &up.input(), lim).unwrap();
    let (res, passes) = parser.parse_all_bodies(ctx, &trees, &up.input(), res).unwrap();
    println!("body passes: {passes} stats {:?}", res.stats);
    (corpus, res)
}

fn kinds_of(res: &ParseResult) -> Vec<u16> {
    (0..res.ast.n_nodes).map(|i| concorde_syntax::ast::kind_of(res.ast.head.as_slice()[i])).collect()
}

fn show(src: &str) {
    let (ctx, parser) = setup();
    let (corpus, res) = parse_full(&ctx, &parser, src);
    for e in &res.errors {
        let ctxs: Vec<&str> = (e.token.saturating_sub(5) as usize..(e.token as usize + 3).min(corpus.n_tokens()))
            .map(|t| corpus.text(t))
            .collect();
        println!("error: token {} {} | {}", e.token, e.message, ctxs.join(" "));
    }
    let f = Flat::new(&res.ast);
    println!("n_nodes {}", res.ast.n_nodes);
    for i in 0..f.head.len() {
        println!(
            "{i}: kind {} lo {} hi {} size {} parent {}",
            concorde_syntax::ast::kind_name(f.kind(i)),
            f.lo[i],
            f.hi[i],
            f.size[i],
            f.parent[i] as i32
        );
    }
    println!("{}", dump_all(&f, &corpus));
    f.check();
    assert!(res.errors.is_empty());
}

#[test]
fn simple_body() {
    show("fn f(a: u8) -> u8 { let x = a + 1 * 2; x.foo(1, 2).bar }");
}

/// Syntax syn cannot parse (nightly): it must parse here and produce the dedicated node kinds.
#[test]
fn nightly_syntax_parses() {
    use concorde_syntax::ast::*;
    let (ctx, parser) = setup();
    for (src, kind) in [
        ("fn f() { builtin # offset_of(S, a); }", E_BUILTIN),
        ("fn f() { const { k#offset_of(Self, Some.0) }; }", E_BUILTIN),
        ("fn f(k: S) { let k#deref(x) = k; }", PAT_BOX),
        ("fn f() { become g(1); }", E_BECOME),
        ("fn f() { do yeet 1; }", E_YEET),
        ("fn f() { let g = gen { yield 1; }; }", E_YIELD),
        ("fn f() { let g = async gen move { yield 1; }; }", E_BLOCK),
        ("fn f() { super let x = 1; }", STMT_LET),
        ("fn f() { let c = const { 1 + 2 }; }", E_BLOCK),
        ("fn f(x: u8) { match x { const { 3 } => {}, _ => {} } }", PAT_CONST),
        ("fn f() { let a = Foo::<{ N + 1 }>::new(); let b: [u8; N * 2] = [0; 2 * N]; }", ARRAY_LEN),
        (
            "fn f() { let c = async move |x| x; let d = for<'a> |x: &'a u8| x; let e = static || {}; let g = const || 1; }",
            E_CLOSURE,
        ),
        ("fn f() { 'a: { break 'a 1 } }", E_BREAK),
        ("fn f() { let p = &raw const x; let q = &raw mut y; }", E_REF),
        ("fn f() { x.0.1; x.await; x?; a as u8 as u16; }", E_TUPLE_FIELD),
        ("fn f() { let Foo::<A, B> { x } = y; let (a, b) = <T as Tr<X, Y>>::f(z); }", STMT_LET),
        ("fn f() { macro_rules! m { () => {} } m!(); m! {} struct S; }", STMT_MACRO),
        ("fn f() { let t = || -> Result<(), Box<dyn Error>> { Ok(()) }(); let _ = || -> i32 { 1 }.abs(); }", E_CALL),
    ] {
        let (corpus, res) = parse_full(&ctx, &parser, src);
        let f = Flat::new(&res.ast);
        f.check();
        let ctxs: Vec<String> = res.errors.iter().map(|e| format!("{} at token {}", e.message, e.token)).collect();
        assert!(res.errors.is_empty(), "`{src}`: {ctxs:?} (tokens: {})", corpus.n_tokens());
        assert!(kinds_of(&res).contains(&kind), "`{src}` has no {} node", kind_name(kind));
    }
}

#[test]
fn syntax_error_in_a_body_is_reported_and_other_bodies_still_parse() {
    let (ctx, parser) = setup();
    let (_, res) = parse_full(&ctx, &parser, "fn a() { let x = ; } fn b() { 1 + 2 } fn c() { f(1 2) }");
    assert_eq!(res.errors.len(), 2, "{:?}", res.errors);
    assert!(res.errors[0].token < res.errors[1].token);
    let kinds = kinds_of(&res);
    assert!(kinds.contains(&concorde_syntax::ast::E_BINARY), "b's body was not parsed");
}

#[test]
fn deep_nesting_grows_the_stack() {
    let (ctx, parser) = setup();
    let ok = format!("fn f() {{ {}1{} }}", "(".repeat(150), ")".repeat(150));
    let (_, res) = parse_full(&ctx, &parser, &ok);
    assert!(res.errors.is_empty(), "{:?}", res.errors);
    assert!(res.stats.retries >= 1 || res.stats.max_stack_words > 128);
    // Hundreds of levels still parse (the stack is retried at 4x up to 12288 words); beyond that the limit is named,
    // as for types (`cpu_errors.rs`). Deeper inputs would keep one GPU thread busy for a long time.
    let deep = format!("fn f() {{ {}1{} }}", "(".repeat(500), ")".repeat(500));
    let (_, res) = parse_full(&ctx, &parser, &deep);
    assert!(res.errors.is_empty(), "{:?}", res.errors.first());
}

#[test]
fn body_capacity_overflow_is_detected_and_retried() {
    let (ctx, parser) = setup();
    let body = "let a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]; if a[0] == 1 { f(a, a, a) } else { g() } ";
    let src = format!("fn f() {{ {} }}", body.repeat(40));
    let corpus = Corpus::from_str(&src);
    let up = Uploaded::new(&ctx, &corpus);
    let batch = ctx.begin_batch().unwrap();
    let trees = tree::encode_token_trees(&ctx, &batch, &up.input()).unwrap();
    batch.commit_and_wait().unwrap();
    let lim = ParseLimits::for_tokens(corpus.n_tokens(), corpus.n_files());
    let headers = parser.parse(&ctx, &trees, &up.input(), lim.clone()).unwrap();
    let reference = {
        let h = parser.parse(&ctx, &trees, &up.input(), lim.clone()).unwrap();
        parser.parse_all_bodies(&ctx, &trees, &up.input(), h).unwrap().0
    };
    let (table, _) = concorde_syntax::bodies::build_body_table(&ctx, &headers.ast).unwrap();
    let mut tiny = ParseLimits::for_bodies(corpus.n_tokens(), 1, headers.stats.pool_used);
    tiny.unit_cap = 2;
    tiny.pool_cap = headers.stats.pool_used + 32;
    tiny.nodes_cap = 8;
    tiny.levels = 1;
    tiny.stack_words = 16;
    let res = parser
        .parse_bodies(&ctx, &trees, &up.input(), headers, &table, concorde_syntax::bodies::Select::All, Some(tiny))
        .unwrap();
    assert!(res.errors.is_empty(), "{:?}", res.errors.first());
    assert!(res.stats.retries >= 3, "retries {}", res.stats.retries);
    assert_eq!(res.ast.n_nodes, reference.ast.n_nodes);
    assert_eq!(&res.ast.head.as_slice()[..res.ast.n_nodes], &reference.ast.head.as_slice()[..res.ast.n_nodes]);
}

/// The nodes started at one token form a chain (long left-deep operator chains need no limit).
#[test]
fn long_operator_and_method_chains() {
    let (ctx, parser) = setup();
    let sum = (0..500).map(|i| format!("a{i}")).collect::<Vec<_>>().join(" + ");
    let chain = ".m(1)".repeat(300);
    let (_, res) = parse_full(&ctx, &parser, &format!("fn f() {{ let s = {sum}; let c = x{chain}; }}"));
    assert!(res.errors.is_empty(), "{:?}", res.errors.first());
    Flat::new(&res.ast).check();
    let kinds = kinds_of(&res);
    assert_eq!(kinds.iter().filter(|&&k| k == concorde_syntax::ast::E_BINARY).count(), 499);
    assert_eq!(kinds.iter().filter(|&&k| k == concorde_syntax::ast::E_METHOD).count(), 300);
}
