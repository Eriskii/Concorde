#![cfg(feature = "syntax")]
//! Expansion inside bodies, on demand.
mod support;
use concorde_expand::arena::k;
use concorde_expand::driver::{CrateInfo, ExpandInput, Expander};
use concorde_expand::syntax_glue::Syn;

fn setup(code: &str) -> (Expander, Syn) {
    let (toks, src, syms) = support::lex(code);
    let mut syn = Syn::new(2).unwrap();
    let p = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
    assert!(p.errors.is_empty(), "{:?}", p.errors);
    let ex = Expander::new(ExpandInput {
        toks,
        src,
        syms,
        arena: p.arena.into_arena(),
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
    // Every expansion is parsed with the entry point of its position: `two!()` in `let y = two!() * a` is the
    // expression `1 + 1`, the pattern macro a tuple pattern, `decl!(x)` a `let` statement.
    let root_kinds = |name: &str, nth: usize| -> u16 {
        let mut found = ex
            .exp_of
            .iter()
            .filter(|(n, _)| {
                ex.sym_text(
                    ex.arena.payload
                        [ex.arena.children(**n as usize).find(|&c| ex.arena.kind(c) == k::PATH_SEG).unwrap()],
                ) == name
            })
            .map(|(n, e)| (*n, *e))
            .collect::<Vec<_>>();
        found.sort();
        ex.arena.kind(ex.expansions[found[nth].1 as usize].root as usize)
    };
    assert_eq!(root_kinds("pair", 0), k::PAT_TUPLE);
    assert_eq!(root_kinds("decl", 0), k::STMT_LET);
    let two: Vec<u16> = (0..2).map(|i| root_kinds("two", i)).collect();
    assert!(two.contains(&k::E_BINARY), "{two:?}");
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
    use concorde_expand::builtins::format::{Count, FmtTrait, Piece};
    let args: Vec<_> = f.pieces.iter().filter_map(|p| if let Piece::Arg(a) = p { Some(a) } else { None }).collect();
    assert_eq!(args.len(), 3);
    assert_eq!((args[0].arg, args[0].trait_), (0, FmtTrait::Display));
    assert_eq!((args[1].arg, args[1].trait_), (1, FmtTrait::Debug));
    assert_eq!((args[2].arg, args[2].align, args[2].width), (0, 3, Count::Lit(5)));
}

#[test]
fn invisible_groups_are_marked() {
    let code = "macro_rules! sq { ($e:expr) => { $e * $e }; }\nfn f() { let y = sq!(1 + 2); let z = (3); }\n";
    let (mut ex, mut syn) = setup(code);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = ex.arena.children(0).find(|&c| ex.arena.kind(c) == k::FN).unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    let a = &ex.arena;
    let parens: Vec<(bool, usize)> = (0..a.len())
        .filter(|&i| a.kind(i) == k::E_PAREN)
        .map(|i| (a.flags(i) & concorde_expand::arena::F_PAREN_INVISIBLE != 0, i))
        .collect();
    // `(1 + 2) * (1 + 2)` has two invisible groups; the written `(3)` is an ordinary one.
    assert_eq!(parens.iter().filter(|p| p.0).count(), 2, "{parens:?}");
    assert_eq!(parens.iter().filter(|p| !p.0).count(), 1, "{parens:?}");
}
