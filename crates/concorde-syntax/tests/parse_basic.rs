mod support;

use concorde_gpu::MetalContext;
use concorde_syntax::parse::{ParseLimits, Parser};
use concorde_syntax::tree;
use support::dump::{Flat, dump_all};
use support::{Corpus, Uploaded};

pub fn parse_src(ctx: &MetalContext, parser: &Parser, src: &str) -> (Corpus, concorde_syntax::parse::ParseResult) {
    let corpus = Corpus::from_str(src);
    let up = Uploaded::new(ctx, &corpus);
    let batch = ctx.begin_batch().unwrap();
    let trees = tree::encode_token_trees(ctx, &batch, &up.input()).unwrap();
    batch.commit_and_wait().unwrap();
    let lim = ParseLimits::for_tokens(corpus.n_tokens(), corpus.n_files());
    let res = parser.parse(ctx, &trees, &up.input(), lim).unwrap();
    (corpus, res)
}

fn setup() -> (MetalContext, Parser) {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let parser = Parser::new(&ctx).unwrap();
    (ctx, parser)
}

#[test]
fn parses_a_function() {
    let (ctx, parser) = setup();
    println!("{}", ctx.report());
    let (corpus, res) =
        parse_src(&ctx, &parser, "pub fn add<T: Copy>(a: T, b: &mut [u8; 3]) -> Vec<T> where T: Sized { 1 + 2 }");
    for e in &res.errors {
        println!("error: file {} token {} {}", e.file, e.token, e.message);
    }
    let f = Flat::new(&res.ast);
    println!("nodes {} stats {:?}", res.ast.n_nodes, res.stats);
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
    assert!(res.errors.is_empty());
    f.check();
}

fn expect_ok(src: &str) {
    let (ctx, parser) = setup();
    let (corpus, res) = parse_src(&ctx, &parser, src);
    for e in &res.errors {
        let ctxs: Vec<&str> = (e.token.saturating_sub(5) as usize..(e.token as usize + 3).min(corpus.n_tokens()))
            .map(|t| corpus.text(t))
            .collect();
        println!("error: token {} {} | {}", e.token, e.message, ctxs.join(" "));
    }
    let f = Flat::new(&res.ast);
    if !res.errors.is_empty() {
        println!("{}", dump_all(&f, &corpus));
    }
    assert!(res.errors.is_empty(), "errors parsing `{src}`");
    f.check();
}

#[test]
fn small_items() {
    for src in [
        "use super::*;",
        "use crate::alloc::Layout;\nuse a::{b, c::d as e, f::*};",
        "macro_rules! m { ($x:tt) => { ( $x ) } }\nmacro_rules! n ( () => () );",
        "struct S; struct T(u8, pub i32); struct U { a: u8, pub b: Vec<u8> }",
        "enum E { A, B(u8), C { x: i32 }, D = 5 }",
        "impl<T: Clone> Foo for Bar<T> where T: Copy { fn f(&self) {} const X: u8 = 1; type Y = u8; }",
        "extern crate foo as bar; extern \"C\" { fn f(x: i32, ...) -> i32; static X: u8; }",
        "pub(crate) const fn f() {} pub unsafe extern \"C\" fn g() {} #[inline] pub(in a::b) async fn h() {}",
        "trait T: A + B { type X: Copy; fn f(&self, x: u8) -> u8; const C: u8 = 1; }",
        "mod a { mod b { fn f() {} } } mod c;",
        "fn f(a: &'a mut dyn Fn(u8) -> u8 + Send, b: *const [u8], c: fn(i32) -> !, d: impl Iterator<Item = u8>) {}",
        "type T = <U as Trait>::X; type V = Foo<'a, 3, {N + 1}, A = u8>; static mut S: u8 = 0;",
        "foo!(a, b); bar! { x } baz![1]; a::b::c!();",
        "fn f((a, b): (u8, u8), [x, .., y]: [u8; 4], Foo { a, b: c, .. }: Foo, &(ref x, mut y): &(u8, u8), 1..=2: u8) {}",
    ] {
        expect_ok(src);
    }
}

#[test]
fn bare_trait_objects_with_plus() {
    let (ctx, parser) = setup();
    let src = "\
        type Result<T> = result::Result<T, Box<error::Error + Send + Sync>>;\n\
        fn f(x: Box<Any + 'static>, g: Box<Fn(i32) -> i32 + Send + 'static>) -> Box<Iterator<Item = u8> + Send> {\n\
            let _ = (x as Box<Any + 'static>);\n\
            let _ = 1 as usize + 2;\n\
            let _ = Box::<error::Error + Send + Sync>::from(0);\n\
            todo!()\n\
        }\n\
        fn g(a: &(Any + 'static), b: Box<::std::error::Error + Send>, c: &dyn Fn() -> i32 + Send) {}\n\
    ";
    let (corpus, res) = parse_src(&ctx, &parser, src);
    assert!(res.errors.is_empty(), "errors parsing bare trait objects: {:?}", res.errors);
    let f = Flat::new(&res.ast);
    f.check();
    let k = concorde_syntax::ast::TY_DYN;
    let bare_dyns: Vec<usize> =
        (0..f.head.len()).filter(|&i| f.kind(i) == k && (f.flags(i) & concorde_syntax::ast::F_BARE) != 0).collect();
    // Header bare trait objects: `error::Error + Send + Sync`, `Any + 'static`, `Fn(i32) -> i32 + Send + 'static`,
    // `Iterator<Item = u8> + Send`, `Any + 'static` (in `&(Any + 'static)`), `::std::error::Error + Send`.
    assert_eq!(bare_dyns.len(), 6, "expected 6 header bare TY_DYN nodes, got {}: {}", bare_dyns.len(), dump_all(&f, &corpus));
    for d in bare_dyns {
        let kids = f.children(d);
        assert!(kids.len() >= 2, "bare TY_DYN must have >= 2 bounds");
        assert_eq!(f.kind(kids[0]), concorde_syntax::ast::TRAIT_BOUND, "first child of bare TY_DYN must be TRAIT_BOUND");
    }
}

#[test]
fn program_size() {
    let p = concorde_syntax::grammar::build().unwrap();
    println!(
        "instructions {} ({} KB), sets {} ({} B), jump tables {} ({} KB)",
        p.len(),
        p.code.len() * 4 / 1024,
        p.sets.len() / 4,
        p.sets.len() * 4,
        p.jump_tables.len() / 128,
        p.jump_tables.len() * 4 / 1024
    );
}
