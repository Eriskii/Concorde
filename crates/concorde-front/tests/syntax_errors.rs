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

#[test]
fn range_patterns_with_global_path_bounds_parse() {
    let src = "#![allow(ellipsis_inclusive_range_patterns)]\nconst NUM1: i32 = 10;\nmod m { pub const NUM2: i32 = 16; }\n\
               fn main() {\n    if let ::NUM1 ... ::m::NUM2 = 11 {} else { panic!() }\n    \
               if let ::NUM1 ..= ::m::NUM2 = 11 {} else { panic!() }\n}\n";
    front("ranges", src, 2015).expect("the front");
}
