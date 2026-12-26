mod support;
use support::*;

#[test]
fn literal_and_ident() {
    let s = expand1("macro_rules! m { () => { fn foo() {} }; } m!();");
    assert_eq!(s, "fn foo ( ) { }");
}

#[test]
fn simple_binding() {
    let s = expand1("macro_rules! m { ($n:ident, $t:ty) => { struct $n(Vec<$t>); }; } m!(Foo, u8);");
    assert_eq!(s, "struct Foo ( Vec < u8 > ) ;");
}

#[test]
fn arms_in_order() {
    let src = "macro_rules! m { (a) => { 1 }; (b $x:tt) => { $x }; ($($t:tt)*) => { 3 }; } m!(a); m!(b 7); m!(c d);";
    let mut lab = Lab::new(src);
    let r: Vec<String> = lab.expand_all().into_iter().map(|r| r.unwrap()).collect();
    assert_eq!(r, ["1", "7", "3"]);
}

#[test]
fn repetition_with_separator() {
    let s = expand1("macro_rules! m { ($($x:expr),* $(,)?) => { [$($x),*] }; } m!(1, 2 + 3, 4,);");
    assert_eq!(s, "[ 1 , 2 + 3 , 4 ]");
}

#[test]
fn nested_repetition() {
    let s = expand1(
        "macro_rules! m { ($($k:ident => [$($v:expr),*]);*) => { $( fn $k() -> Vec<u8> { vec![$($v),*] } )* }; } m!(a => [1, 2]; b => []; c => [3]);",
    );
    assert_eq!(
        s,
        "fn a ( ) -> Vec < u8 > { vec ! [ 1 , 2 ] } fn b ( ) -> Vec < u8 > { vec ! [ ] } fn c ( ) -> Vec < u8 > { vec ! [ 3 ] }"
    );
}

#[test]
fn expr_fragment_is_grouped() {
    let mut lab = Lab::new("macro_rules! m { ($e:expr) => { $e * 2 }; } m!(1 + 2);");
    let r = lab.expand_all();
    r.into_iter().next().unwrap().unwrap();
    // The invisible parens are in the token buffer but not in the normalized text.
    let n = lab.toks.len();
    assert_eq!(lab.pretty(n - 7, n), "1 + 2 * 2");
    assert!(lab.toks.flags[n - 7..n].iter().any(|f| f & concorde_expand::tok::F_INVIS != 0));
}

/// An `expr` fragment ends where rustc's parser ends the expression: before a token that starts another operand, or a
/// `{` after a group or a literal; `else`, `in`, the blocks of `if` / `match` / `for` and struct literals continue it
/// (`$($e:expr)+` without a separator, as hex's `from_hex_array_impl! { 1 2 3 .. }`).
#[test]
fn expr_fragments_end_as_rustc_ends_them() {
    let s = expand1(
        "macro_rules! m { ($($e:expr)+) => { $( [$e] )+ }; } \
         m!(1 2 x.len() f(y) -3 if a { b } else if c { d } else { e } { f } match x { _ => 1 } \
         for i in v { s } S { x: 1 } |x| x + 1 { g } return break 'a 'b' a as u8 'c' continue 'd e);",
    );
    assert_eq!(
        s,
        // As rustc splits it (`-Zunpretty=expanded` of `stringify!($e)`): `S { x: 1 } |x| x + 1` is a bit-or.
        "[ 1 ] [ 2 ] [ x . len ( ) ] [ f ( y ) - 3 ] [ if a { b } else if c { d } else { e } ] [ { f } ] \
         [ match x { _ => 1 } ] [ for i in v { s } ] [ S { x : 1 } | x | x + 1 ] [ { g } ] [ return break 'a 'b' ] \
         [ a as u8 ] [ 'c' ] [ continue 'd ] [ e ]"
    );
}

#[test]
fn expr_fragment_distinguishes_a_tag_from_a_path_or_label() {
    let mut lab = Lab::new(
        "macro_rules! choose { ($e:expr) => { expr }; (tag: $e:expr) => { tagged }; } \
         choose!(tag: 3); choose!(tag::value::<u8>()); choose!('a: loop { break 'a; }); \
         choose!(|x: u8| x); choose!(other: 3);",
    );
    let mut out = lab.expand_all().into_iter();
    for expected in ["tagged", "expr", "expr", "expr"] {
        assert_eq!(out.next().unwrap().unwrap(), expected);
    }
    assert!(out.next().unwrap().is_err(), "a different tag must not match either arm");
}

#[test]
fn ty_path_prefix_gets_angle_brackets() {
    let s = expand1("macro_rules! m { ($t:ty) => { $t::new() }; } m!(Vec<u8>);");
    assert_eq!(s, "Vec < u8 > :: new ( )");
    let s = expand1("macro_rules! m { ($t:ty) => { $t::MAX }; } m!(u8);");
    assert_eq!(s, "u8 :: MAX");
}

#[test]
fn metavar_expressions() {
    let s =
        expand1("macro_rules! m { ($($t:ident),+) => { [$(${index()} ${ignore($t)}),+] ${count($t)} }; } m!(a, b, c);");
    assert_eq!(s, "[ 0 , 1 , 2 ] 3");
}

#[test]
fn dollar_crate_and_defsite_context() {
    let mut lab = Lab::new("macro_rules! m { ($x:ident) => { $crate::f($x) }; } m!(a);");
    lab.expand_all().into_iter().next().unwrap().unwrap();
    let n = lab.toks.len();
    // `$crate` is marked with the expansion's context, `a` keeps the call site's.
    assert_eq!(lab.toks.aux[n - 7], concorde_expand::tok::DOLLAR_CRATE);
    assert_ne!(lab.toks.ctx[n - 7], 0);
    assert_eq!(lab.toks.ctx[n - 2], 0);
}

#[test]
fn joint_flag_does_not_leak_across_junctions() {
    // `&$x` where `$x` starts with `&`: must not glue into `&&`.
    let mut lab = Lab::new("macro_rules! m { ($x:tt) => { &$x }; } m!(&);");
    lab.expand_all().into_iter().next().unwrap().unwrap();
    let n = lab.toks.len();
    assert_eq!(lab.toks.flags[n - 2] & concorde_expand::tok::F_JOINT, 0);
}

#[test]
fn compound_operator_is_one_token() {
    let src = "macro_rules! m { (=> $x:tt) => { 1 }; ($a:tt $b:tt $c:tt) => { 2 }; } m!(=> 5); m!(= > 5);";
    let mut lab = Lab::new(src);
    let r: Vec<String> = lab.expand_all().into_iter().map(|r| r.unwrap()).collect();
    assert_eq!(r, ["1", "2"]);
}

#[test]
fn tt_muncher_terminates() {
    let src = "macro_rules! count { () => {0}; ($h:tt $($t:tt)*) => {1 + count!($($t)*)}; } count!(a b c d);";
    // One step of the muncher: head consumed, rest passed on.
    assert_eq!(expand1(src), "1 + count ! ( b c d )");
}

#[test]
fn plus_repetition() {
    let s = expand1("macro_rules! m { ($(#[$a:meta])+) => { [$($a),+] }; } m!(#[x] #[y(1)] #[z = 2]);");
    assert_eq!(s, "[ x , y ( 1 ) , z = 2 ]");
    let s = expand1("macro_rules! m { ($($x:ident)+) => { 0 }; } m!(a b c);");
    assert_eq!(s, "0");
}

#[test]
fn forwarded_expr_keeps_opaque_tt_and_rejects_ident_and_literal() {
    // Forwarded `$e:expr` (`a::b`, bare `x`, `{ 3 }`) must stay a single opaque `$t:tt`, never match `$i:ident`,
    // and never match a literal token inside the expression.
    let src = "\
        macro_rules! probe { \
            (x) => { lit_x }; \
            ($i:ident) => { ident }; \
            ($t:tt) => { one_tt }; \
            ($($t:tt)*) => { many_tt }; \
        } \
        macro_rules! fwd { ($e:expr) => { probe!($e) }; } \
        fwd!(x); fwd!(a::b); fwd!({ 3 });";
    let mut lab = Lab::new(src);
    let r: Vec<String> = lab.expand_all().into_iter().map(|r| r.unwrap()).collect();
    assert_eq!(r, ["probe ! ( x )", "probe ! ( a :: b )", "probe ! ( { 3 } )"]);
}
