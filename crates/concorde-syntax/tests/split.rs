//! Splitting big units into chunks must not change the AST: parse with and without splitting and compare arenas.

mod support;

use concorde_gpu::MetalContext;
use concorde_syntax::parse::{ParseLimits, Parser};
use concorde_syntax::tree;
use support::dump::Flat;
use support::{Corpus, Uploaded};

fn parse_with(ctx: &MetalContext, parser: &Parser, corpus: &Corpus, split_big: u32, chunk: u32) -> Flat {
    let up = Uploaded::new(ctx, corpus);
    let batch = ctx.begin_batch().unwrap();
    let trees = tree::encode_token_trees(ctx, &batch, &up.input()).unwrap();
    batch.commit_and_wait().unwrap();
    let mut lim = ParseLimits::for_tokens(corpus.n_tokens(), corpus.n_files());
    lim.split_big = split_big;
    lim.chunk = chunk;
    let res = parser.parse(ctx, &trees, &up.input(), lim).unwrap();
    assert!(res.errors.is_empty(), "{:?}", res.errors.first());
    Flat::new(&res.ast)
}

#[test]
fn split_parse_equals_unsplit_parse() {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let parser = Parser::new(&ctx).unwrap();
    let lib = support::library_dir();
    let mut paths = Vec::new();
    for d in ["core/src", "alloc/src", "std/src"] {
        support::lexer::collect_rs_files(&lib.join(d), &mut paths);
    }
    let corpus = Corpus::from_files(&paths);
    let whole = parse_with(&ctx, &parser, &corpus, u32::MAX, 512);
    whole.check();
    for (split_big, chunk) in [(2048, 512), (256, 64), (64, 16), (16, 1)] {
        let split = parse_with(&ctx, &parser, &corpus, split_big, chunk);
        assert_eq!(whole.head.len(), split.head.len(), "node count with split_big={split_big} chunk={chunk}");
        for i in 0..whole.head.len() {
            if (whole.head[i], whole.parent[i], whole.size[i], whole.lo[i], whole.hi[i], whole.pay[i])
                != (split.head[i], split.parent[i], split.size[i], split.lo[i], split.hi[i], split.pay[i])
            {
                panic!(
                    "node {i} differs with split_big={split_big} chunk={chunk}: kind {} lo {} vs kind {} lo {}",
                    whole.kind(i),
                    whole.lo[i],
                    split.kind(i),
                    split.lo[i]
                );
            }
        }
        split.check();
    }
}

#[test]
fn body_table_lists_every_opaque_body() {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let parser = Parser::new(&ctx).unwrap();
    let corpus = Corpus::from_str(
        "fn a() { 1 } struct S { f: [u8; 3] } const C: u8 = 2; enum E { X = 4 } trait T { fn d() {} fn n(); }",
    );
    let up = Uploaded::new(&ctx, &corpus);
    let batch = ctx.begin_batch().unwrap();
    let trees = tree::encode_token_trees(&ctx, &batch, &up.input()).unwrap();
    batch.commit_and_wait().unwrap();
    let lim = ParseLimits::for_tokens(corpus.n_tokens(), corpus.n_files());
    let res = parser.parse(&ctx, &trees, &up.input(), lim).unwrap();
    let batch = ctx.begin_batch().unwrap();
    let table = concorde_syntax::bodies::encode_body_table(&ctx, &batch, &res.ast).unwrap();
    batch.commit_and_wait().unwrap();
    let flat = Flat::new(&res.ast);
    let expect: Vec<usize> = (0..flat.head.len())
        .filter(|&i| (concorde_syntax::ast::FN_BODY..=concorde_syntax::ast::CONST_ARG).contains(&flat.kind(i)))
        .collect();
    let n = table.count.as_slice()[0] as usize;
    assert_eq!(n, expect.len());
    assert_eq!(n, 5, "fn body, array length, const init, discriminant, default method body");
    for (k, &node) in expect.iter().enumerate() {
        assert_eq!(table.nodes.as_slice()[k] as usize, node);
        let u = table.units.as_slice()[k];
        assert_eq!((u[0], u[1], u[2]), (flat.lo[node], flat.hi[node], res.ast.rec.as_slice()[node]));
        assert_eq!(
            u[3],
            concorde_syntax::isa::ENTRY_BODY_BASE + (flat.kind(node) - concorde_syntax::ast::FN_BODY) as u32
        );
    }
}

#[test]
fn parse_is_deterministic() {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let parser = Parser::new(&ctx).unwrap();
    let lib = support::library_dir();
    let mut paths = Vec::new();
    support::lexer::collect_rs_files(&lib.join("core/src"), &mut paths);
    let corpus = Corpus::from_files(&paths);
    let first = parse_with(&ctx, &parser, &corpus, 128, 32);
    for _ in 0..3 {
        let again = parse_with(&ctx, &parser, &corpus, 128, 32);
        assert!(
            first.head == again.head
                && first.parent == again.parent
                && first.size == again.size
                && first.lo == again.lo
                && first.hi == again.hi
                && first.pay == again.pay,
            "two runs of the same input produced different arenas"
        );
    }
}
