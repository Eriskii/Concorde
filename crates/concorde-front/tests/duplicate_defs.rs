//! End-to-end regression tests for duplicate definition rejection (rustc E0428) through `concorde_front::run`.
//! Run with `--test-threads=1`.

mod common;

use concorde_front::{Options, run};
use concorde_load::UserCrate;

fn run_front(name: &str, src: &str) -> Result<concorde_front::Front, String> {
    let dir = std::env::temp_dir().join(format!("concorde-dup-defs-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let root = dir.join("main.rs");
    std::fs::write(&root, src).unwrap();
    let mut o = Options::new(common::library_dir());
    o.bodies = true;
    o.defer_body_paths = true;
    o.user = Some(UserCrate { name: name.into(), root, edition: 2021, debug: true, features: vec![], cfgs: vec![] });
    let r = run(&o, std::time::Instant::now());
    let _ = std::fs::remove_dir_all(dir);
    r
}

fn expect_dup(name: &str, src: &str, item: &str, line_col: &str) {
    let e = match run_front(name, src) {
        Ok(_) => panic!("{name}: expected E0428 duplicate error for `{item}`, but front succeeded"),
        Err(e) => e,
    };
    assert!(
        e.contains("E0428") && e.contains(&format!("`{item}`")) && e.contains(&format!("main.rs:{line_col}")),
        "{name}: unexpected error: {e}"
    );
}

#[test]
fn duplicate_definitions_fail_the_front() {
    expect_dup("dup_main", "fn main() {}\nfn main() {}\n", "main", "2:4");
    expect_dup("unit_struct_vs_fn", "struct S;\nfn S() {}\nfn main() {}\n", "S", "2:4");
    expect_dup("tuple_struct_vs_fn", "struct S(i32);\nfn S() {}\nfn main() {}\n", "S", "2:4");
    expect_dup("dup_enum_variant", "enum E {\n    A,\n    A,\n}\nfn main() {}\n", "A", "3:5");
    expect_dup("dup_in_mod", "mod m {\n    fn f() {}\n    fn f() {}\n}\nfn main() {}\n", "f", "3:8");
    expect_dup(
        "dup_in_inline_body_mod",
        "fn main() {\n    mod inner {\n        fn x() {}\n        fn x() {}\n    }\n}\n",
        "x",
        "4:12",
    );
    // `macro_rules!` is semi-transparent: two invocations defining the same item collide.
    expect_dup(
        "macro_rules_item_collision",
        "macro_rules! mk { () => { fn dup() {} }; }\nmk!();\nmk!();\nfn main() {}\n",
        "dup",
        "1:30",
    );
}

#[test]
fn valid_non_duplicate_definitions_pass_the_front() {
    let src = "\
#![feature(decl_macro)]

#[cfg(unix)]
fn platform_fn() {}
#[cfg(windows)]
fn platform_fn() {}

#[cfg(any())]
struct DeadDup;
struct DeadDup;

mod same_name {}
fn same_name() {}

struct Braced {}
fn Braced() {}

struct ConstNs {}
const ConstNs: i32 = 1;

const _: () = ();
const _: () = ();

macro_rules! textual { () => {}; }
macro_rules! textual { () => {}; }

// Opaque `macro` 2.0 items from separate invocations have distinct hygiene and must not collide.
macro hygienic_item() {
    fn hidden_helper() {}
}
hygienic_item!();
hygienic_item!();

mod a { pub struct FromUse; }
use a::FromUse;
struct FromUse;

fn main() {}
";
    run_front("valid_cases", src).expect("all valid non-duplicate cases must pass the front");
}

#[test]
fn expanded_std_graph_has_zero_duplicate_defs() {
    let mut o = Options::new(common::library_dir());
    o.bodies = true;
    o.defer_body_paths = true;
    let f = run(&o, std::time::Instant::now()).expect("std front must succeed");
    let dups = f.resolved.duplicate_defs(
        &f.staged.arena(),
        f.staged.resolve_input().hygiene,
        Some(f.staged.aux.as_slice()),
        0,
    );
    if !dups.is_empty() {
        let mut msg = format!("found {} duplicates in expanded std:\n", dups.len());
        for d in dups.iter().take(20) {
            let name = String::from_utf8_lossy(f.ex.syms.text(&f.ex.src, d.name));
            let at1 = f.ex.locate(d.first_tok as usize);
            let at2 = f.ex.locate(d.dup_tok as usize);
            msg.push_str(&format!(
                "  crate={} cont={} ns={} name=`{name}` first={at1:?} dup={at2:?}\n",
                d.krate, d.container, d.ns
            ));
        }
        panic!("{msg}");
    }
}
