//! Spot checks on the real std graph: well-known re-exports and preludes, taken from what the library documents.

mod common;
use common::World;
use concorde_resolve::consts::{NS_MACRO, NS_TYPE, NS_VALUE};

fn world() -> World {
    World::std_user(&[("lib.rs", "pub struct Marker;\n")])
}

#[test]
fn reexports() {
    let w = world();
    let cases: &[(&str, u32, &str)] = &[
        ("std::vec::Vec", NS_TYPE, "struct alloc::vec::Vec"),
        ("std::string::String", NS_TYPE, "struct alloc::string::String"),
        ("std::boxed::Box", NS_TYPE, "struct alloc::boxed::Box"),
        ("std::rc::Rc", NS_TYPE, "struct alloc::rc::Rc"),
        ("std::sync::Arc", NS_TYPE, "struct alloc::sync::Arc"),
        ("std::option::Option", NS_TYPE, "enum core::option::Option"),
        ("std::result::Result", NS_TYPE, "enum core::result::Result"),
        ("std::collections::HashMap", NS_TYPE, "struct std::collections::hash::map::HashMap"),
        ("std::collections::HashSet", NS_TYPE, "struct std::collections::hash::set::HashSet"),
        ("std::collections::BTreeMap", NS_TYPE, "struct alloc::collections::btree::map::BTreeMap"),
        ("std::iter::Iterator", NS_TYPE, "trait core::iter::traits::iterator::Iterator"),
        ("std::io::Write", NS_TYPE, "trait core::io::write::Write"),
        ("std::fmt::Display", NS_TYPE, "trait core::fmt::Display"),
        ("std::cmp::Ordering", NS_TYPE, "enum core::cmp::Ordering"),
        ("std::mem::swap", NS_VALUE, "fn core::mem::swap"),
        ("std::option::Option::Some", NS_VALUE, "variant core::option::Option::Some"),
        ("std::vec", NS_MACRO, "macro alloc::macros::vec"),
        ("std::println", NS_MACRO, "macro std::macros::println"),
    ];
    let mut bad = Vec::new();
    for (path, ns, want) in cases {
        let got = w.show("user", path, *ns);
        if got != *want {
            bad.push(format!("{path}: got `{got}`, want `{want}`"));
        }
    }
    assert!(bad.is_empty(), "\n{}", bad.join("\n"));
}

#[test]
fn std_prelude_for_user_crate() {
    let w = world();
    for (name, ns, want) in [
        ("Vec", NS_TYPE, "struct alloc::vec::Vec"),
        ("String", NS_TYPE, "struct alloc::string::String"),
        ("Option", NS_TYPE, "enum core::option::Option"),
        ("Some", NS_VALUE, "variant core::option::Option::Some"),
        ("Iterator", NS_TYPE, "trait core::iter::traits::iterator::Iterator"),
        ("Clone", NS_TYPE, "trait core::clone::Clone"),
        ("Box", NS_TYPE, "struct alloc::boxed::Box"),
        ("drop", NS_VALUE, "fn core::mem::drop"),
    ] {
        assert_eq!(w.show("user", name, ns), want, "prelude name {name}");
    }
}
