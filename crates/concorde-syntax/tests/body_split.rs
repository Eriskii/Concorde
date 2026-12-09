//! Cutting long bodies into chunk units must not change the AST: parse every body of the whole rust-src library
//! (3k files) with and without cutting (and with absurdly small chunks) and compare the arenas node by node.

mod support;

use concorde_gpu::MetalContext;
use concorde_syntax::bodies::{Select, build_body_table};
use concorde_syntax::parse::{ParseLimits, Parser};
use concorde_syntax::tree;
use support::dump::Flat;
use support::{Corpus, Uploaded};

fn parse_bodies_with(
    ctx: &MetalContext,
    parser: &Parser,
    corpus: &Corpus,
    split_big: u32,
    chunk: u32,
) -> (Flat, usize) {
    let up = Uploaded::new(ctx, corpus);
    let batch = ctx.begin_batch().unwrap();
    let trees = tree::encode_token_trees(ctx, &batch, &up.input()).unwrap();
    batch.commit_and_wait().unwrap();
    let lim = ParseLimits::for_tokens(corpus.n_tokens(), corpus.n_files());
    let mut res = parser.parse(ctx, &trees, &up.input(), lim).unwrap();
    let mut units = 0;
    loop {
        let (table, _) = build_body_table(ctx, &res.ast).unwrap();
        if table.is_empty() {
            break;
        }
        let k = table.len();
        let tokens: usize = table.units.as_slice()[..k].iter().map(|u| (u[1] - u[0]) as usize).sum();
        let mut lim = ParseLimits::for_bodies(tokens, k, res.stats.pool_used);
        lim.split_big = split_big;
        lim.chunk = chunk;
        res = parser.parse_bodies(ctx, &trees, &up.input(), res, &table, Select::All, Some(lim)).unwrap();
        assert!(res.errors.is_empty(), "{:?}", res.errors.first());
        units += res.stats.units;
    }
    (Flat::new(&res.ast), units)
}

#[test]
fn cut_bodies_equal_whole_bodies() {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let parser = Parser::new(&ctx).unwrap();
    let lib = support::library_dir();
    let mut paths = Vec::new();
    support::lexer::collect_rs_files(&lib, &mut paths);
    let corpus = Corpus::from_files(&paths);
    let (whole, whole_units) = parse_bodies_with(&ctx, &parser, &corpus, u32::MAX, 512);
    whole.check();
    println!("whole: {} nodes, {} units", whole.head.len(), whole_units);
    for (split_big, chunk) in [(96, 48), (32, 8), (8, 1), (2, 1)] {
        let (split, units) = parse_bodies_with(&ctx, &parser, &corpus, split_big, chunk);
        println!("split_big {split_big} chunk {chunk}: {units} units");
        assert!(units > whole_units, "nothing was cut with split_big={split_big}");
        assert_eq!(whole.head.len(), split.head.len(), "node count with split_big={split_big} chunk={chunk}");
        for i in 0..whole.head.len() {
            if (whole.head[i], whole.parent[i], whole.size[i], whole.lo[i], whole.hi[i], whole.pay[i])
                != (split.head[i], split.parent[i], split.size[i], split.lo[i], split.hi[i], split.pay[i])
            {
                let f = |x: &Flat| (x.kind(i), x.flags(i), x.parent[i] as i64, x.size[i], x.lo[i], x.hi[i], x.pay[i]);
                let around = |x: &Flat| {
                    (i.saturating_sub(3)..i + 3).map(|j| (x.kind(j), x.size[j], x.lo[j])).collect::<Vec<_>>()
                };
                panic!(
                    "node {i} differs with split_big={split_big} chunk={chunk}:\nwhole {:?}\nsplit {:?}\nwhole around {:?}\nsplit around {:?}",
                    f(&whole),
                    f(&split),
                    around(&whole),
                    around(&split)
                );
            }
        }
        split.check();
    }
}
