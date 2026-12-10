//! Error paths: parse errors, unbalanced delimiters, bounded-resource overflow and the stack limit.

mod support;

use concorde_gpu::MetalContext;
use concorde_syntax::parse::{ParseLimits, ParseResult, Parser};
use concorde_syntax::tree;
use support::{Corpus, Uploaded};

fn setup() -> (MetalContext, Parser) {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let parser = Parser::new(&ctx).unwrap();
    (ctx, parser)
}

fn run(ctx: &MetalContext, parser: &Parser, corpus: &Corpus, lim: impl FnOnce(&mut ParseLimits)) -> ParseResult {
    let up = Uploaded::new(ctx, corpus);
    let batch = ctx.begin_batch().unwrap();
    let trees = tree::encode_token_trees(ctx, &batch, &up.input()).unwrap();
    batch.commit_and_wait().unwrap();
    let mut l = ParseLimits::for_tokens(corpus.n_tokens(), corpus.n_files());
    lim(&mut l);
    parser.parse(ctx, &trees, &up.input(), l).unwrap()
}

#[test]
fn syntax_error_is_reported_and_other_files_still_parse() {
    let (ctx, parser) = setup();
    let corpus = Corpus::from_sources(vec![
        ("ok.rs".into(), "fn a() {} struct S;".to_string()),
        ("bad.rs".into(), "fn b() {} struct T(u8) enum E { A }".to_string()),
        ("ok2.rs".into(), "const C: u8 = 1;".to_string()),
    ]);
    let res = run(&ctx, &parser, &corpus, |_| {});
    assert_eq!(res.errors.len(), 1, "{:?}", res.errors);
    assert_eq!(res.errors[0].file, 1);
    assert!(res.errors[0].message.contains("expected"), "{}", res.errors[0].message);
    // Files 0 and 2 produced their nodes: FILE + FN + FN_BODY... and FILE + CONST + TY_PATH + CONST_INIT.
    let kinds: Vec<u16> =
        (0..res.ast.n_nodes).map(|i| concorde_syntax::ast::kind_of(res.ast.head.as_slice()[i])).collect();
    assert_eq!(kinds.iter().filter(|&&k| k == concorde_syntax::ast::FILE).count(), 3);
    assert!(kinds.contains(&concorde_syntax::ast::CONST_INIT));
}

#[test]
fn unbalanced_delimiters_skip_only_their_file() {
    let (ctx, parser) = setup();
    let mut corpus = Corpus::from_sources(vec![
        ("a.rs".into(), "fn a() { ( ) }".to_string()),
        ("b.rs".into(), "fn b() {}".to_string()),
    ]);
    // proc-macro2 rejects unbalanced sources: damage file a's token buffer (drop its last `}`).
    let a_last = corpus.toks.lo.iter().position(|&l| l >= corpus.file_start[1]).unwrap() - 1;
    for v in [&mut corpus.toks.kind, &mut corpus.toks.flags] {
        v.remove(a_last);
    }
    for v in [&mut corpus.toks.lo, &mut corpus.toks.hi, &mut corpus.toks.aux] {
        v.remove(a_last);
    }
    let res = run(&ctx, &parser, &corpus, |_| {});
    assert_eq!(res.errors.len(), 1);
    assert_eq!(res.errors[0].file, 0);
    assert!(res.errors[0].message.contains("delimiter"));
    let roots = (0..res.ast.n_nodes).filter(|&i| res.ast.parent.as_slice()[i] == u32::MAX).count();
    assert_eq!(roots, 1, "only file b has a tree");
}

#[test]
fn capacity_overflow_is_detected_and_retried() {
    let (ctx, parser) = setup();
    let mut src = String::new();
    for i in 0..300 {
        src.push_str(&format!("fn f{i}(a: u8) -> Vec<u8> {{ }}\n"));
    }
    src.push_str(&format!("impl X {{ {} }}", "fn g() {} ".repeat(400)));
    let corpus = Corpus::from_str(&src);
    let res = run(&ctx, &parser, &corpus, |l| {
        l.unit_cap = 2;
        l.pool_cap = 64;
        l.nodes_cap = 64;
        l.levels = 1;
        l.split_big = 64;
        l.chunk = 16;
    });
    assert!(res.errors.is_empty(), "{:?}", res.errors.first());
    assert!(res.stats.retries >= 3, "retries {}", res.stats.retries);
    let reference = run(&ctx, &parser, &corpus, |_| {});
    assert_eq!(res.ast.n_nodes, reference.ast.n_nodes);
    assert_eq!(&res.ast.head.as_slice()[..res.ast.n_nodes], &reference.ast.head.as_slice()[..res.ast.n_nodes]);
}

/// Stack words the stack-limit tests stop growing at: nesting that exceeds it costs a few milliseconds of GPU time,
/// whereas exceeding the real `MAX_STACK_WORDS` (8192) takes ~900 levels and well over 100 ms in one command buffer
/// (the CPU twin checks that depth: `cpu_errors::stack_limit_at_the_real_cap_is_reported`).
const TEST_MAX_STACK: usize = 512;

#[test]
fn stack_limit_is_reported_never_silent() {
    let (ctx, parser) = setup();
    // Nesting beyond the (lowered) cap: the driver retries with a bigger stack, then names the limit.
    let depth = 120;
    let src = format!("type T = {}u8{};", "Vec<".repeat(depth), ">".repeat(depth));
    let res = run(&ctx, &parser, &Corpus::from_str(&src), |l| l.max_stack_words = TEST_MAX_STACK);
    assert_eq!(res.errors.len(), 1, "{:?}", res.errors);
    assert!(res.errors[0].message.contains("stack limit of 512 words"), "{}", res.errors[0].message);
    assert!(res.stats.retries >= 1);
}

#[test]
fn moderate_nesting_grows_the_stack() {
    let (ctx, parser) = setup();
    // A moderately deep type parses: the stack grows automatically.
    let src = format!("type T = {}u8{};", "Vec<".repeat(100), ">".repeat(100));
    let res = run(&ctx, &parser, &Corpus::from_str(&src), |_| {});
    assert!(res.errors.is_empty(), "{:?}", res.errors);
    assert!(res.stats.max_stack_words > 128);
}
