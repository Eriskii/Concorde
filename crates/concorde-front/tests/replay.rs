//! Inputs that once tripped the GPU watchdog, replayed on the CPU twins of every GPU stage they reach
//! (`concorde_front::replay`): they must parse, give a well-nested arena and keep every twin's loop counts small.
//!
//! `tests/ui/pattern/match-struct-var-having-boxed-field.rs` (2026-12-10 23:26): `E::StructVar { box boxed }`, a box
//! pattern in struct-field shorthand, was a parse error (the grammar wanted a name after the optional `ref`/`mut`).
//! No twin came near its fuel on it before the fix either; the grammar now reads it as `boxed: box boxed`.
//!
//! `tests/ui/binding/pat-ranges.rs` (2026-12-12, a 5 s GPU wait, then a crash in the splice): `::NUM1 ... ::m::NUM2`,
//! a range pattern with a global lower bound, was read as a lone path and the `...` was a parse error; the body's
//! arena, with subtree sizes of 0 and -1, made the splice write 4.29M rows into columns of 2.95M. The front now stops
//! at any parse error (`tests/syntax_errors.rs`) and the splice checks that what it placed nests.
//! CPU only (no command buffer is submitted); it loads the whole std graph.

use concorde_front::replay;

const REPRO: &str = "#![feature(box_patterns)]
enum E {
    StructVar { boxed: Box<i32> },
}
fn main() {
    let a = E::StructVar { boxed: Box::new(3) };
    match a {
        E::StructVar { box boxed } => {}
    }
}
";

/// The shorthand forms of the tests/ui file, and its non-shorthand ones.
const FORMS: &str = "#![feature(box_patterns)]
enum E {
    StructVar { boxed: Box<i32> },
}
fn main() {
    let mut a = E::StructVar { boxed: Box::new(3) };
    match a { E::StructVar { box boxed } => {} }
    match a { E::StructVar { box ref boxed } => {} }
    match a { E::StructVar { box mut boxed } => {} }
    match a { E::StructVar { box ref mut boxed } => {} }
    match a { E::StructVar { ref boxed } => {} }
    match a { E::StructVar { ref mut boxed } => {} }
    match a { E::StructVar { mut boxed } => {} }
    let mut a = E::StructVar { boxed: Box::new(3) };
    match a { E::StructVar { boxed: box ref mut num } => {} }
    match a { E::StructVar { boxed: ref mut num } => {} }
}
";

fn check(name: &str, src: &str) {
    let dir = std::env::temp_dir().join(format!("concorde-replay-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(format!("{name}.rs"));
    std::fs::write(&file, src).unwrap();
    let r = replay::run(&file).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert!(r.parse_errors.is_empty(), "{name}: {:?}", r.parse_errors);
    assert_eq!(r.bad_nodes, 0, "{name}: badly nested nodes");
    assert_eq!(r.out_of_fuel, 0, "{name}: a walk twin ran out of fuel");
    for (i, p) in r.early.iter().enumerate() {
        assert!(p.failed.is_empty(), "{name}: early batch pass {i}: failed units {:?}", p.failed);
        // The longest unit of the std bodies takes 1,702 interpreter steps.
        assert!(p.max_steps < 4096, "{name}: early batch pass {i}: a unit took {} steps", p.max_steps);
    }
    // The user crate's body walks: 26 and 135 nodes.
    assert!(r.user_walks.total < 1024, "{name}: user walks {:?}", r.user_walks);
    assert!(r.user.1 > r.user.0 && r.defs > 0 && r.header_paths > 0);
}

#[test]
fn box_pattern_in_field_shorthand() {
    check("repro", REPRO);
    check("forms", FORMS);
}

/// tests/ui `binding/pat-ranges.rs` as it is (its `::` paths name the crate root in 2015; the replay's edition only
/// changes what they resolve to, not the parse or the arena).
const PAT_RANGES: &str = "#![allow(ellipsis_inclusive_range_patterns)]
const NUM1: i32 = 10;
mod m {
    pub const NUM2: i32 = 16;
}
fn main() {
    if let NUM1 ... m::NUM2 = 10 {} else { panic!() }
    if let ::NUM1 ... ::m::NUM2 = 11 {} else { panic!() }
    if let -13 ... -10 = 12 { panic!() } else {}
    if let NUM1 ..= m::NUM2 = 10 {} else { panic!() }
    if let ::NUM1 ..= ::m::NUM2 = 11 {} else { panic!() }
    if let -13 ..= -10 = 12 { panic!() } else {}
}
";

#[test]
fn range_patterns_with_global_paths() {
    check("pat_ranges", PAT_RANGES);
}
