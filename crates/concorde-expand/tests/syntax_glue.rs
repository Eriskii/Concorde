#![cfg(feature = "syntax")]
mod support;
use concorde_expand::arena::k;
use concorde_expand::syntax_glue::Syn;

#[test]
fn macro_nodes_have_the_documented_shape() {
    let (t, _src, _syms) = support::lex("macro_rules! m { () => {} } m!(1, 2); struct S; m2! { x }");
    let mut syn = Syn::new(2).unwrap();
    let p = syn.parse(&t, 0, t.len(), &[0]).unwrap();
    assert!(p.errors.is_empty(), "{:?}", p.errors);
    let a = &p.arena.into_arena();
    let kinds: Vec<u16> = (0..a.len()).map(|i| a.kind(i)).collect();
    println!("{kinds:?}");
    let file = 0;
    let items: Vec<u16> = a.children(file).map(|c| a.kind(c)).collect();
    assert_eq!(items, [k::MACRO_RULES, k::MACRO_CALL, k::STRUCT, k::MACRO_CALL]);
    let call = a.children(file).nth(1).unwrap();
    let parts: Vec<u16> = a.children(call).map(|c| a.kind(c)).collect();
    assert_eq!(parts, [k::PATH_SEG, k::DELIM]);
    // Token ranges: the call covers `m ! ( 1 , 2 ) ;`.
    assert_eq!(a.tok_hi[call] - a.tok_lo[call], 8);
}
