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
    // In a body (it used to run as an empty `main`).
    fails_at("body", "fn main() {\n    let x = 1 +;\n}\n", "parse error: ", "2:16");
    // In a macro's output: the call is named.
    fails_at(
        "output",
        "macro_rules! m { () => { 1 + } }\nfn main() {\n    let _ = m!();\n}\n",
        "macro's output",
        "3:13",
    );
    // In an item header (it used to lose `main`).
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
    fails_at(
        "pin",
        "fn main() {\n    let mut x = 1;\n    let _ = &pin mut x;\n}\n",
        "unsupported: pin ergonomics",
        "3:13",
    );
    fails_at(
        "for_await",
        "async fn f(s: S) {\n    for await x in s {}\n}\nfn main() {}\n",
        "unsupported: `for await`",
        "2:5",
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
