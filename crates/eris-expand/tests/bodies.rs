#![cfg(feature = "syntax")]
//! Expansion inside bodies, on demand.
mod support;
use eris_expand::arena::{Arena, NONE, k};
use eris_expand::driver::{CrateInfo, ExpandInput, Expander};
use eris_expand::syntax_glue::Syn;

fn setup(code: &str) -> (Expander, Syn) {
    let (toks, src, syms) = support::lex(code);
    let mut syn = Syn::new(2).unwrap();
    let p = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
    assert!(p.errors.is_empty(), "{:?}", p.errors);
    let ex = Expander::new(ExpandInput {
        toks,
        src,
        syms,
        arena: p.arena,
        crates: vec![CrateInfo {
            name: "t".into(),
            edition: 2024,
            root: 0,
            cfg: Default::default(),
            env: vec![],
            deps: vec![],
        }],
    });
    (ex, syn)
}

fn kinds_under(a: &Arena, n: usize) -> Vec<u16> {
    (n..a.end(n)).map(|i| a.kind(i)).collect()
}

#[test]
fn expression_statement_and_pattern_macros_in_a_body() {
    let code = r#"
macro_rules! two { () => { 1 + 1 }; }
macro_rules! decl { ($n:ident) => { let $n = two!(); }; }
macro_rules! pair { ($a:pat, $b:pat) => { ($a, $b) }; }
fn f() {
    decl!(x);
    let pair!(a, b) = (x, 2);
    let y = two!() * a;
}
"#;
    let (mut ex, mut syn) = setup(code);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = ex.arena.children(0).find(|&c| ex.arena.kind(c) == k::FN).unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    assert_eq!(leaves.len(), 1);
    let st = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    // decl!, the two!() inside it, the pattern macro and the second two!().
    assert_eq!(st.invocations, 4, "{st:?}");
    // The parsed body exists and every macro node inside it has an expansion.
    let root = ex.body_root[&leaves[0]] as usize;
    let macros: Vec<usize> = (root..ex.arena.end(root))
        .filter(|&i| matches!(ex.arena.kind(i), k::E_MACRO | k::STMT_MACRO | k::PAT_MACRO))
        .collect();
    assert_eq!(macros.len(), 3);
    for m in macros {
        assert!(ex.exp_of.contains_key(&(m as u32)), "node {m} of kind {} not expanded", ex.arena.kind(m));
    }
    // `two!()` expands to the binary expression `1 + 1`.
    let e = &ex.expansions[*ex.exp_of.values().next().unwrap() as usize];
    assert_ne!(e.root, NONE);
    assert!(kinds_under(&ex.arena, e.root as usize).contains(&k::E_BLOCK));
}

#[test]
fn format_args_becomes_a_dedicated_node() {
    let code = r#"
#[rustc_builtin_macro]
macro_rules! format_args { ($($t:tt)*) => {}; }
fn f(x: u32) { let s = format_args!("{} and {x:?} {0:>5}", x + 1); }
"#;
    let (mut ex, mut syn) = setup(code);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = ex.arena.children(0).find(|&c| ex.arena.kind(c) == k::FN).unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    let node = (0..ex.arena.len()).find(|&i| ex.arena.kind(i) == k::E_FORMAT_ARGS).expect("an E_FORMAT_ARGS node");
    let f = &ex.formats[ex.arena.payload[node] as usize];
    // `x + 1` and the captured `x` are the two children.
    assert_eq!(f.n_args, 2);
    assert_eq!(ex.arena.children(node).count(), 2);
    use eris_expand::builtins::format::{Count, FmtTrait, Piece};
    let args: Vec<_> = f.pieces.iter().filter_map(|p| if let Piece::Arg(a) = p { Some(a) } else { None }).collect();
    assert_eq!(args.len(), 3);
    assert_eq!((args[0].arg, args[0].trait_), (0, FmtTrait::Display));
    assert_eq!((args[1].arg, args[1].trait_), (1, FmtTrait::Debug));
    assert_eq!((args[2].arg, args[2].align, args[2].width), (0, 3, Count::Lit(5)));
}
