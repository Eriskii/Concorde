//! Differential test against `syn`. The library run is long: `cargo test --release -p concorde-syntax --test oracle -- --ignored --nocapture`.

mod support;

use concorde_gpu::MetalContext;
use concorde_syntax::parse::Parser;
use std::path::PathBuf;
use support::oracle::{compare, compare_with, read_sources};

fn setup() -> (MetalContext, Parser) {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let parser = Parser::new(&ctx).unwrap();
    (ctx, parser)
}

#[test]
fn snippets_agree_with_syn() {
    let (ctx, parser) = setup();
    let srcs = [
        "use a::{b, c::d as e, f::*}; use ::x::y; pub(crate) struct S<T: Clone = u8, const N: usize = 3>(pub u8, T) where T: Copy; ",
        "#[derive(Debug)] enum E<'a> { A, B(&'a str, u8), C { x: [u8; 3], y: Vec<Option<u8>> }, D = 1 + 2 }",
        "pub trait T<X>: A + B + 'static where X: Clone { type Y: Copy + ?Sized; fn f(&self, a: u8) -> u8; const C: u8 = 1; }",
        "impl<T, U> Trait<U> for Vec<T> where T: Into<U>, for<'a> &'a T: Copy { fn g(&mut self, (a, b): (u8, u8), [x, .., y]: [u8; 4]) { 1 } }",
        "unsafe impl Send for X {} impl !Sync for Y {} impl<T> Z for T {}",
        "extern \"C\" { fn printf(f: *const u8, ...) -> i32; static X: u8; } extern crate foo as bar;",
        "type T = <U as Trait>::X; type V = Foo<'a, 3, {N + 1}, A = u8>; static mut S: u8 = 0; const C: () = ();",
        "fn f(a: &'a mut (dyn Fn(u8) -> u8 + Send), b: *const [u8], c: fn(i32) -> !, d: impl Iterator<Item = u8>, e: unsafe extern \"C\" fn(u8), g: for<'a> fn(&'a u8)) {}",
        "macro_rules! m { ($x:tt) => { $x } } foo!(a, b); bar! { x } a::b::c![1, 2, 3];",
        "fn p(Foo { a, ref b, mut c, d: 1..=3, .. }: Foo, &(ref x, mut y): &(u8, u8), Some(z): Option<u8>, _: u8, w @ _: u8, A::B(1, ..): A::B) {}",
        "mod a { pub mod b { pub(in a) fn f() {} } } mod c;",
        "pub async fn a() {} pub const unsafe fn b() {} pub unsafe extern \"C\" fn c() {}",
    ];
    let sources: Vec<(PathBuf, String)> =
        srcs.iter().enumerate().map(|(i, s)| (format!("s{i}.rs").into(), s.to_string())).collect();
    let rep = compare(&ctx, &parser, sources);
    println!("{}", rep.summary());
    for (p, e) in &rep.syn_rejected {
        println!("syn rejected {}: {e}", p.display());
    }
    assert!(rep.syn_rejected.is_empty() && rep.parse_error_files.is_empty() && rep.lex_rejected.is_empty());
    assert_eq!(rep.items_disagree, 0, "{}", rep.summary());
}

#[test]
#[ignore]
fn library_agrees_with_syn() {
    let (ctx, parser) = setup();
    let lib = support::library_dir();
    let dirs: Vec<PathBuf> = match std::env::var("ORACLE_DIRS") {
        Ok(v) => v.split(',').map(|d| lib.join(d)).collect(),
        Err(_) => vec![lib.clone()],
    };
    let mut paths = Vec::new();
    for d in &dirs {
        support::lexer::collect_rs_files(d, &mut paths);
    }
    let full = std::env::var_os("ORACLE_BODIES").is_some();
    let rep = compare_with(&ctx, &parser, read_sources(&paths), full);
    println!("{}", rep.summary());
    println!("syn rejected:");
    if std::env::var_os("ORACLE_VERBOSE").is_some() {
        for (p, e) in &rep.syn_rejected {
            println!("  {}: {e}", p.strip_prefix(&lib).unwrap_or(p).display());
        }
    }
    let mut by_line: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    for (p, e) in &rep.syn_rejected {
        let line_no: usize =
            e.split("line: ").nth(1).and_then(|r| r.split(',').next()).and_then(|n| n.trim().parse().ok()).unwrap_or(1);
        let text = std::fs::read_to_string(p).unwrap_or_default();
        let line = text.lines().nth(line_no - 1).unwrap_or("").trim().to_string();
        let key = line.split(['{', '(', '<', ':']).next().unwrap_or("").trim().to_string();
        by_line.entry(format!("{} | {}", e.split(" at ").next().unwrap_or(""), key)).or_default().push(format!(
            "{}:{line_no}: {}",
            p.strip_prefix(&lib).unwrap_or(p).display(),
            line
        ));
    }
    for (k, v) in &by_line {
        println!("  {:4} x {k}", v.len());
        println!("          e.g. {}", v[0]);
    }
    for (p, m) in rep.parse_error_files.iter().take(30) {
        println!("  our parse error: {} {m}", p.strip_prefix(&lib).unwrap_or(p).display());
    }
}

#[test]
fn body_snippets_agree_with_syn() {
    let (ctx, parser) = setup();
    let srcs = [
        "fn f(a: u8) -> u8 { let x = a + 1 * 2; x.foo(1, 2).bar }",
        "fn g() { let y: Vec<u8> = vec![1, 2]; if y.len() > 1 && y[0] == 1 { return; } else if let Some(z) = y.get(0) { drop(z) } else { loop { break } } }",
        "fn h(x: Option<u8>) -> u8 { match x { Some(n) if n > 3 => n, Some(0) | None => 0, Some(n) => { n + 1 } } }",
        "fn c() { let f = |a: u8, b| a + b; let g = move || -> u8 { 3 }; f(1, 2); g(); }",
        "struct S { a: u8, b: u8 } fn s() -> S { let a = 1; S { a, b: 2 } } fn t(s: S) -> u8 { let S { a, .. } = s; a as u8 + s.b }",
        "fn r() { for i in 0..10 { if i % 2 == 0 { continue } } 'a: loop { while true { break 'a; } } let _ = (1, 2).0; let t = ((1, 2), 3); t.0.1; }",
        "fn u(p: *const u8) -> u8 { unsafe { *p.add(1) } } fn v() { let a = [0u8; 4]; let b = &a[1..3]; let c = &mut [1, 2]; x = y = 3; a += 1; }",
        "fn w() { foo!(1, 2); bar! { x } let z = baz![1, 2]; println!(\"{}\", 1) }",
        "fn x() { fn inner() -> u8 { 1 } struct L; impl L { fn m(&self) {} } use std::mem; const K: u8 = 3; inner(); }",
        "fn y() { let v = Vec::<u8>::new(); let w = <u8 as Default>::default(); let n = a.b::<u8>(); let q = x as usize + y as u8; }",
        "fn z(a: i32, b: i32) -> bool { -a < b || !(a == b) && a >= 0 || a << 2 >> 1 == b & 3 | 4 ^ 5 }",
        "const N: usize = 3 + 4; static S: [u8; N] = [0; N]; enum E { A = 1 + 2, B } fn arr(a: [u8; 2 * 3]) {}",
        "async fn af() { let x = async { 1 }.await; let y = async move { x }; y.await?; }",
        "fn lc() { if let Some(a) = x && a > 1 && let Ok(b) = y { } while let Some(i) = it.next() { } let Some(q) = r else { return }; }",
        "fn rg() { let a = ..; let b = 1..; let c = ..2; let d = 1..=2; let e = ..=3; for _ in 0.. {} match x { 1..=3 => {}, _ => {} } }",
        "fn blk() { { 1 } { 2 } if a { 1 } else { 2 }.to_string(); match a { _ => 1 }.foo(); unsafe { f() } - 1; let _ = 1; }",
        "fn attrs() { #[allow(unused)] let x = 1; #[cfg(a)] foo(); let s = S { #[cfg(b)] a: 1, c }; let t = [#[cfg(x)] 1, 2]; }",
    ];
    let sources: Vec<(PathBuf, String)> =
        srcs.iter().enumerate().map(|(i, s)| (format!("b{i}.rs").into(), s.to_string())).collect();
    let rep = compare_with(&ctx, &parser, sources, true);
    println!("{}", rep.summary());
    for (p, e) in &rep.syn_rejected {
        println!("syn rejected {}: {e}", p.display());
    }
    for (p, e) in &rep.parse_error_files {
        println!("our parse error {}: {e}", p.display());
    }
    assert!(rep.syn_rejected.is_empty() && rep.parse_error_files.is_empty() && rep.lex_rejected.is_empty());
    assert_eq!(rep.items_disagree, 0, "{}", rep.summary());
}
