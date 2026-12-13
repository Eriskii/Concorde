// `stringify!` prints its tokens as rustc's token-stream printer does: a space after a token only where its source
// had whitespace (`Vec<i32>` stayed `Vec < i32 >`: tests/ui `macros/issue-37175.rs`), template tokens of a
// `macro_rules!` always spaced but their delimiters as written, a `$x:ident` or a non-`tt` fragment spaced after
// (`$a+$b` is `1 + 2`), rustc's `space_between` rules (`f(x)`, `x.y`, `a;`, `m! (c)`, `#[a]`, `$x`), braces spaced
// inside as their open brace was, doc comments as `#[doc = r".."]`, and lines broken at 78 columns.
macro_rules! e2 { ($a:expr, $b:expr) => { stringify!($a+$b) } }
macro_rules! i1 { ($a:ident) => { stringify!($a+1) } }
macro_rules! t1 { ($a:tt) => { stringify!($a+1) } }
macro_rules! ty1 { ($t:ty) => { stringify!($t) } }
macro_rules! ty2 { ($t:ty) => { stringify!(<$t>::x) } }
macro_rules! ex1 { ($e:expr) => { stringify!($e) } }
macro_rules! ex3 { ($e:expr) => { stringify!(f($e);) } }
macro_rules! tmpl { () => { stringify!(a+b c ; d {x} {} [y] (z) a.b c!(d)) } }
macro_rules! tts { ($($t:tt)*) => { stringify!($($t)*) } }
macro_rules! tt2 { ($($t:tt)*) => { tts!($($t)*) } }
macro_rules! lt { ($l:lifetime) => { stringify!(&$l x) } }
macro_rules! pt { ($p:path) => { stringify!($p::y) } }
macro_rules! li { ($l:literal) => { stringify!($l;) } }
macro_rules! id2 { ($a:ident) => { stringify!($a.b $a(c) $a!()) } }
macro_rules! vi { ($v:vis) => { stringify!($v fn) } }
macro_rules! me { ($m:meta) => { stringify!(#[$m]) } }
macro_rules! tb { ($b:block) => { stringify!($b) } }

fn main() {
    println!("[{}]", e2!(1, 2));
    println!("[{}]", i1!(x));
    println!("[{}]", t1!(x));
    println!("[{}]", ty1!(Vec<i32>));
    println!("[{}]", ty1!(Vec < i32 >));
    println!("[{}]", ty2!(Vec<i32>));
    println!("[{}]", ex1!(1+2));
    println!("[{}]", ex1!(a . b ( c )));
    println!("[{}]", ex3!(x));
    println!("[{}]", tmpl!());
    println!("[{}]", tts!(a+b c ; d));
    println!("[{}]", tt2!(a+b {c} ( d )));
    println!("[{}]", lt!('a));
    println!("[{}]", pt!(a::b));
    println!("[{}]", li!(3));
    println!("[{}]", id2!(q));
    println!("[{}]", vi!(pub(crate)));
    println!("[{}]", me!(a = "b"));
    println!("[{}]", tb!({ a }));
    println!("[{}]", tb!({a}));
    println!("[{}]", stringify!(a+b, a + b, a+ b, a,b, a ;));
    println!("[{}]", stringify!(loop {} {true} { true} {true }));
    println!("[{}]", stringify!(f( x ) x . y # [a] if x { a } else { b }));
    println!("[{}]", stringify!(x::<T> ::y a=>b, c => d, e= >f));
    println!("[{}]", stringify!(&&x, & &y, &mut z, *const u8));
    println!("[{}]", stringify!(#![a] #[b] $x $ y));
    println!("[{}]", stringify!(fn f(x: u8) -> u8 { x }));
    println!("[{}]", stringify!(m!{a} m! {b} m ! (c) m![d]));
    println!("[{}]", stringify!(  'a: loop { break 'a; }));
    println!("[{}]", stringify!(x/*c*/+y));
    println!("[{}]", stringify!(1..2, 1 ..= 3, ..));
    println!("[{}]", stringify!(a //c
        +b));
    println!("[{}]", stringify!(r#type b"x" 'c' 1u8 1.0e3));
    println!("[{}]", stringify!(/// doc
    x));
    println!("[{}]", stringify!(a{b}c[d]e(f) if !x {} x? ? a !b));
    println!("[{}]", stringify!(fn(u8) pub(crate) Self(x) r#fn(x) let (a) match (b) self(c) super(d)));
    println!("[{}]", stringify!(aaaaaaaaaa + bbbbbbbbbbbbb + cccccccccccccccc + dddddddddddddddddd + eeeeeeeeeeeeeeee + ffffffffff));
    println!("[{}]", stringify!(fn foo() { let x = 1; let y = 2; let z = 3; let wwwwwwwww = 4; let qqqqqqqqqqqqq = 5; }));
}
