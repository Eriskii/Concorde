//! A parse error anywhere fails the front with its position, as rustc fails the build. A unit that fails to parse
//! leaves nodes whose subtree sizes are not consistent: spliced, they copied nodes twice (tests/ui
//! `binding/pat-ranges.rs` wrote 4.29M rows into columns of 2.95M) or dropped a body (a `main` whose body did not parse
//! ran as an empty one). And the range pattern that hit it, `::A ... ::m::B`, parses. Run with `--test-threads=1`.

mod common;

use concorde_front::{Options, run};
use concorde_load::UserCrate;

/// Runs the front (with bodies) on `src` as the user crate `name`.
fn front(name: &str, src: &str, edition: u16) -> Result<(), String> {
    let dir = std::env::temp_dir().join(format!("concorde-syntax-errors-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let root = dir.join("main.rs");
    std::fs::write(&root, src).unwrap();
    let mut o = Options::new(common::library_dir());
    o.bodies = true;
    o.user = Some(UserCrate { name: name.into(), root, edition, debug: true, features: vec![], cfgs: vec![] });
    let r = run(&o, std::time::Instant::now()).map(|_| ());
    let _ = std::fs::remove_dir_all(dir);
    r
}

fn fails_at(name: &str, src: &str, what: &str, line_col: &str) {
    let e = front(name, src, 2021).expect_err("a parse error must fail the front");
    assert!(e.contains(what) && e.ends_with(&format!("main.rs:{line_col}")), "{name}: {e}");
}

#[test]
fn parse_errors_fail_the_front_with_their_position() {
    // In a body (not an empty `main`).
    fails_at("body", "fn main() {\n    let x = 1 +;\n}\n", "parse error: ", "2:16");
    // In a macro's output: the call is named.
    fails_at(
        "output",
        "macro_rules! m { () => { 1 + } }\nfn main() {\n    let _ = m!();\n}\n",
        "macro's output",
        "3:13",
    );
    // In an item header (`main` is not lost).
    fails_at("header", "fn main() {}\nstruct ;\n", "parse error: ", "2:8");
}

/// Single, list and glob delegations are fns of the merged arena (`splice/deleg.rs`), so the front takes them.
#[test]
fn delegations_pass_the_front() {
    let src = "trait T { fn f(&self) -> i32 { 1 } fn g(&self) -> i32 { 2 } }\nstruct S;\nimpl T for S {\n    \
               reuse T::f;\n    reuse T::{g as h};\n}\nfn main() {\n    reuse T::f as k { &S }\n}\n\
               struct U(S);\nimpl T for U {\n    reuse T::* { &self.0 }\n}\nreuse impl T for (S,) { &self.0 }\n";
    front("reuse", src, 2021).expect("the front");
}

#[test]
fn range_patterns_with_global_path_bounds_parse() {
    let src = "#![allow(ellipsis_inclusive_range_patterns)]\nconst NUM1: i32 = 10;\nmod m { pub const NUM2: i32 = 16; }\n\
               fn main() {\n    if let ::NUM1 ... ::m::NUM2 = 11 {} else { panic!() }\n    \
               if let ::NUM1 ..= ::m::NUM2 = 11 {} else { panic!() }\n}\n";
    front("ranges", src, 2015).expect("the front");
}

/// Syntax that parses but that no later stage implements yet fails the front with its position, instead of compiling
/// the program without it (an ignored `reuse` fell back to a trait's default method and "passed").
#[test]
fn parsed_but_unsupported_syntax_fails_the_front() {
    // A glob delegation's trait is found by its name before resolve (`splice/deleg.rs`).
    fails_at(
        "reuse_glob",
        "trait T { fn f(&self) -> i32 { 1 } }\nstruct S;\nimpl T for S {\n    reuse Nope::* { 1 }\n}\nfn main() {}\n",
        "unsupported: glob fn delegation whose trait is not found",
        "4:5",
    );
    // Pin ergonomics in bodies and plain fn signatures are supported, while `&pin mut self` and `&pin` in
    // non-signature headers (struct fields, type aliases, nested generic args) must still fail in `splice/check.rs`.
    fails_at(
        "pin_self",
        "struct S;\nimpl S {\n    fn f(&pin mut self) {}\n}\nfn main() {}\n",
        "unsupported: pin ergonomics (`&pin mut self`)",
        "3:10",
    );
    fails_at(
        "pin_field",
        "struct S<'a> {\n    x: &'a pin mut i32,\n}\nfn main() {}\n",
        "unsupported: pin ergonomics (`&pin mut T` / `&pin const T` in a signature)",
        "2:8",
    );
}

/// A macro's statement-position output of any size keeps every statement (480 steps of four statements: the unit ran
/// out of its instruction budget and the statements after about 300 were lost).
#[test]
fn big_statement_macro_outputs_parse() {
    let steps = "k ".repeat(480);
    let src = format!(
        "macro_rules! steps {{ ($s:ident: $($t:tt)*) => {{ $( let _ = stringify!($t); $s = $s.wrapping_add(1); \
         $s = $s ^ ($s as u8 as u64); $s = $s + (($s as u16) as u64) * 3; )* }}; }}\n\
         fn main() {{\n    let mut s = 0u64;\n    steps!(s: {steps});\n    println!(\"{{}}\", s);\n}}\n"
    );
    front("big_stmts", &src, 2021).expect("the front");
}

/// A macro, an attribute or a derive that is not there is an error with its place, wherever it stands (rustc 1.99 names
/// the same ones, but for `later!`, which it wants defined above its use), and so is a call that no rule fits.
#[test]
fn unknown_names_fail_the_front() {
    let src = r##"#[derive(Default)] enum E { #[default] A, B }
#[derive(Clone)] enum F { #[default] A, B }
#[clippy::foo] fn a() {}
#[clip::foo] fn b() {}
#[diagnostic::nope] fn c() {}
#[std::prelude::v1::test] fn d() {}
#[::core::prelude::v1::nope] fn e() {}
fn m1() { later!(); #[nope1] let x = 1; #[nope2] println!(); match 1 { #[nope4] _ => {} } }
struct G<#[nope5] T> { #[nope6] t: T }
fn p(#[nope7] x: u32) {}
#[cfg(any())] #[nope8] fn z() {}
#[cfg_attr(all(), nope9)] fn z2() {}
#[cfg_attr(any(), nope10)] fn z3() {}
macro_rules! later { () => {} }
macro_rules! k { ($(#[$m:meta])* fn $i:ident() {}) => { $(#[$m])* fn $i() {} } }
k!(#[nope11] fn z4() {});
k!(#[inline] fn z5() {});
#[unsafe(nope12)] fn z6() {}
#[derive(std::clone::Clone, Nope13)] struct H;
mod mm { nope14::x!(); type T = nope15!(); std::thread::nope16!(1); }
k!(two words);
#[cfg(any())] nope17!();
mod off { #![cfg(any())] nope18!(); #[nope19] fn f() {} }
fn main() { let _ = nope20!(1, 2); }
"##;
    let e = front("unknown", src, 2024).expect_err("unknown names must fail the front");
    let lines: Vec<&str> = e.lines().collect();
    let got: Vec<String> = lines
        .chunks(2)
        .map(|c| {
            let what = c[0].trim_start_matches("error: ").trim_start_matches("cannot find ");
            let what = what.trim_end_matches(" in this scope");
            format!("{} {}", c[1].rsplit("main.rs:").next().unwrap(), what.replace('`', ""))
        })
        .collect();
    let want = [
        "2:29 attribute default",
        "4:3 attribute clip::foo",
        "7:3 attribute ::core::prelude::v1::nope",
        "8:23 attribute nope1",
        "8:43 attribute nope2",
        "8:74 attribute nope4",
        "9:12 attribute nope5",
        "9:26 attribute nope6",
        "10:8 attribute nope7",
        "12:19 attribute nope9",
        "16:6 attribute nope11",
        "18:10 attribute nope12",
        "19:29 derive macro Nope13",
        "20:10 macro nope14::x",
        "20:33 macro nope15",
        "20:44 macro std::thread::nope16",
        "21:1 no rules expected this token in macro call",
        "24:21 macro nope20",
    ];
    assert_eq!(got, want, "{e}");
}

/// What `unknown_names_fail_the_front` must not touch: attributes of rustc, of tools, of derives and of `cfg_attr`s.
#[test]
fn known_names_pass_the_front() {
    let src = r##"#![feature(register_tool, rustc_attrs, extern_item_impls)]
#![register_tool(my_tool, other_tool)]
#![allow(dead_code, unused)]
#![doc = "text"]
#![cfg_attr(any(), nope)]
#![recursion_limit = "256"]
//! Text.
#[my_tool::anything(goes, here)] fn a() {}
#[other_tool::anything] fn b() {}
#[rustfmt::skip] #[clippy::all] #[miri::x] #[rust_analyzer::y]
#[diagnostic::on_unimplemented(message = "m")] trait T1 {}
#[rustc_dummy(any thing)] #[must_use] #[inline(always)] #[track_caller] #[cold] fn c() -> u8 { 1 }
#[unsafe(no_mangle)] #[unsafe(link_section = "__TEXT,__x")] pub extern "C" fn d() {}
#[cfg_attr(all(), inline, cfg_attr(all(), must_use))] #[cfg_attr(any(), nope)] fn e() -> u8 { 2 }
#[derive(Clone, Copy, Debug, Default, PartialEq)] #[non_exhaustive] #[repr(u8)]
enum E { #[default] #[doc = "x"] A = 1, #[doc(hidden)] B }
#[std::prelude::v1::derive(Clone)] #[deprecated(since = "1", note = "n")] struct S { #[allow(unused)] x: u8 }
#[test] fn t() {}
#[core::prelude::v1::test] fn t2() {}
#[test] #[ignore] #[should_panic(expected = "x")] fn t3() {}
macro_rules! with {
    ($(#[$m:meta])* $v:vis fn $i:ident() { $(#[$n:meta] $e:expr;)* }) => { $(#[$m])* $v fn $i() { $(#[$n] $e;)* } }
}
with!(#[inline] #[doc = "y"] /** z */ pub fn f() { #[allow(unused)] 1 + 1; #[cfg(any())] 2; });
#[macro_use] mod below {
    #[macro_export] macro_rules! found { () => { 7 } }
    #[allow(unused)] macro_rules! here { ($t:ty) => { $t } }
}
#[cfg(any())] #[nope] fn off() { nope!() }
fn g(#[cfg(any())] #[nope] x: u8, #[allow(unused)] y: here!(u8)) -> u8 {
    #[allow(unused_mut)] let mut z = found!();
    match y { #[cfg(all())] 1 => {} #[cold] _ => {} }
    z
}
#[global_allocator] static A: std::alloc::System = std::alloc::System;
#[eii] fn greet(x: u64);
#[greet] fn greet_here(_x: u64) {}
mod eiis {
    #[core::prelude::v1::eii(hook)] pub fn hooked() -> u32;
    #[eii(count)] static COUNT: u32;
    #[count] static C: u32 = 7;
}
#[eiis::hook] fn hook_here() -> u32 { 1 }
fn main() { f(); g(1); #[expect(unused_variables)] let q = 1; }
"##;
    front("known", src, 2024).expect("the front");
}
