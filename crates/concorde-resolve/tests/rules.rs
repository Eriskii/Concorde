//! One test per resolution rule, on tiny crates. Every crate is `no_core`, so the tests bring their own preludes.

mod common;
use common::{World, crates, one_crate};
use concorde_resolve::consts::{NS_MACRO, NS_TYPE, NS_VALUE, pf};

const T: u32 = NS_TYPE;
const V: u32 = NS_VALUE;
const M: u32 = NS_MACRO;

fn lib(src: &str) -> World {
    one_crate("t", &[("lib.rs", src)])
}

#[test]
fn simple_renamed_and_group_imports() {
    let w = lib("pub mod a { pub struct S; pub fn f() {} pub mod b { pub struct Deep; } }
         use a::S;
         use a::f as g;
         use a::{b::Deep, b};
         use a::b::{self as bb};
         pub mod user { pub use crate::S as Renamed; }");
    assert_eq!(w.at("t", "", "S", T), "struct t::a::S");
    assert_eq!(w.at("t", "", "S", V), "struct t::a::S", "a unit struct is in both namespaces");
    assert_eq!(w.at("t", "", "g", V), "fn t::a::f");
    assert_eq!(w.at("t", "", "f", V), "none", "renamed away");
    assert_eq!(w.at("t", "", "Deep", T), "struct t::a::b::Deep");
    assert_eq!(w.at("t", "", "b", T), "mod t::a::b");
    assert_eq!(w.at("t", "", "bb", T), "mod t::a::b", "`self` in a group imports the module");
    assert_eq!(w.at("t", "user", "Renamed", T), "struct t::a::S");
}

#[test]
fn glob_shadowing_and_visibility() {
    let w = lib("mod src { pub struct A; pub struct B; struct Private; pub fn same() {} }
         mod other { pub struct B; pub fn same() {} }
         pub mod m {
             pub struct A;
             pub use crate::src::*;       // A is shadowed by the explicit item
         }
         pub mod n { pub use crate::src::*; pub use crate::other::*; }
         pub mod child { pub struct Hidden; fn secret() {} pub mod inner { pub use super::*; } }");
    assert_eq!(w.at("t", "m", "A", T), "struct t::m::A", "explicit beats glob");
    assert_eq!(w.at("t", "m", "B", T), "struct t::src::B");
    assert_eq!(w.at("t", "m", "Private", T), "none", "private items are not glob-imported");
    assert_eq!(w.at("t", "n", "same", V), "fn t::src::same", "two globs, same name, different items: first, flagged");
    let q = w.ask_in(w.module("t", "n"), "same", V, concorde_resolve::consts::NONE);
    assert!(q.flags & pf::AMBIGUOUS != 0, "glob/glob ambiguity is reported");
    assert_eq!(w.at("t", "n", "A", T), "struct t::src::A");
    assert_eq!(w.at("t", "child::inner", "Hidden", T), "struct t::child::Hidden", "a child sees its parent's items");
    assert_eq!(w.at("t", "child::inner", "secret", V), "fn t::child::secret", "even private ones, through `super::*`");
}

#[test]
fn reexport_chains_and_visibility_clipping() {
    let w = lib("mod a { pub struct X; pub(crate) struct Y; }
         mod b { pub use crate::a::X; pub use crate::a::Y; }
         mod c { pub use crate::b::X; pub use crate::b::Y; }
         pub mod d { pub use crate::c::X; pub use crate::c::Y; }
         pub mod e { pub use crate::d::X as Far; }");
    assert_eq!(w.at("t", "e", "Far", T), "struct t::a::X");
    assert_eq!(w.at("t", "d", "Y", T), "struct t::a::Y");
    // `pub use` of a pub(crate) item is only visible in the crate: the entry's visibility is clipped.
    let r = &w.r;
    let d = w.module("t", "d");
    let y = w.syms[&b"Y"[..]];
    let e = r.entries().into_iter().find(|e| e.0 == d && e.2 == y && e.1 == T).unwrap();
    assert_eq!(r.vis_text(e.4, &|id| w.name(id)), format!("pub(in {})", "t"));
}

#[test]
fn path_roots() {
    let w = lib("pub struct R;
         pub mod a { pub struct A; pub mod b { pub struct B;
             pub use super::A as UpA; pub use super::super::R as UpUp; pub use crate::R as FromCrate;
             pub use self::inner::I; pub mod inner { pub struct I; } } }");
    assert_eq!(w.at("t", "a::b", "UpA", T), "struct t::a::A");
    assert_eq!(w.at("t", "a::b", "UpUp", T), "struct t::R");
    assert_eq!(w.at("t", "a::b", "FromCrate", T), "struct t::R");
    assert_eq!(w.at("t", "a::b", "I", T), "struct t::a::b::inner::I");
    assert_eq!(w.at("t", "a::b", "super::A", T), "struct t::a::A");
    assert_eq!(w.at("t", "a::b", "crate::a::b::B", T), "struct t::a::b::B");
}

#[test]
fn enums_traits_and_constructors() {
    let w = lib("pub enum E { Unit, Tuple(u8), Named { x: u8 } }
         pub struct Tup(pub u8);
         pub struct Named { x: u8 }
         mod use_all { pub use crate::E::*; }
         mod use_some { pub use crate::E::{Unit as U, Tuple}; }
         pub trait Tr { type Out; const C: u8; fn f(); }
         impl E { pub fn new() {} }");
    assert_eq!(w.at("t", "use_all", "Unit", T), "variant t::E::Unit");
    assert_eq!(w.at("t", "use_all", "Unit", V), "variant t::E::Unit");
    assert_eq!(w.at("t", "use_all", "Tuple", V), "variant t::E::Tuple", "tuple variants have a constructor");
    assert_eq!(w.at("t", "use_all", "Named", V), "none", "struct variants only live in the type namespace");
    assert_eq!(w.at("t", "use_all", "Named", T), "variant t::E::Named");
    assert_eq!(w.at("t", "use_some", "U", V), "variant t::E::Unit");
    assert_eq!(w.at("t", "", "Tup", V), "struct t::Tup", "tuple struct constructor");
    assert_eq!(w.at("t", "", "Named", V), "none", "named-field structs have no constructor");
    assert_eq!(w.at("t", "", "Tr::Out", T), "assoc_ty t::Tr::Out");
    assert_eq!(w.at("t", "", "Tr::f", V), "assoc_fn t::Tr::f");
    assert_eq!(w.at("t", "", "E::Tuple", V), "variant t::E::Tuple");
    assert_eq!(w.at("t", "", "E::new", V), "enum t::E +1", "inherent items of an enum are type-relative");
}

#[test]
fn private_items_and_visibility_forms() {
    let w = lib("mod a { struct Priv; pub(crate) struct Crate; pub(super) struct Sup; pub(in crate::a) struct InA;
                 pub mod b { pub(in crate::a) struct InPath; pub(super) struct ToA; } }
         mod c { pub use crate::a::Crate; }
         mod d { pub use crate::a::Priv; }");
    assert_eq!(w.at("t", "c", "Crate", T), "struct t::a::Crate");
    assert_eq!(w.at("t", "d", "Priv", T), "none", "a private item cannot be imported from outside");
    let r = &w.r;
    let find = |m: &str, name: &str| {
        let c = w.module("t", m);
        let id = w.syms[name.as_bytes()];
        r.entries()
            .into_iter()
            .find(|e| e.0 == c && e.2 == id && e.1 == T)
            .map(|e| r.vis_text(e.4, &|i| w.name(i)))
            .unwrap()
    };
    assert_eq!(find("a", "Priv"), "pub(in t::a)");
    assert_eq!(find("a", "Crate"), "pub(in t)");
    assert_eq!(find("a", "Sup"), "pub(in t)");
    assert_eq!(find("a", "InA"), "pub(in t::a)");
    assert_eq!(find("a::b", "InPath"), "pub(in t::a)");
    assert_eq!(find("a::b", "ToA"), "pub(in t::a)");
}

#[test]
fn extern_crates_and_editions() {
    let w = crates(&[
        ("dep", &[("lib.rs", "pub struct D; pub mod m { pub fn f() {} } pub use self::m::f as g;")], 2021, &[]),
        (
            "c18",
            &[("lib.rs", "use dep::D; use ::dep::m; pub use dep::g; pub mod x { pub use dep::D as DD; }")],
            2018,
            &[("dep", 0)],
        ),
        (
            "c15",
            &[("lib.rs", "extern crate dep; use dep::D; use ::dep::m::f; mod y { use dep::D as Q; pub use dep::m; }")],
            2015,
            &[("dep", 0)],
        ),
    ]);
    assert_eq!(w.at("c18", "", "D", T), "struct dep::D");
    assert_eq!(w.at("c18", "", "m", T), "mod dep::m");
    assert_eq!(w.at("c18", "", "g", V), "fn dep::m::f");
    assert_eq!(w.at("c18", "x", "DD", T), "struct dep::D", "extern prelude is visible in submodules");
    assert_eq!(w.at("c15", "", "D", T), "struct dep::D", "2015: `extern crate` item, root-relative use");
    assert_eq!(w.at("c15", "", "f", V), "fn dep::m::f");
    assert_eq!(w.at("c15", "y", "Q", T), "struct dep::D", "2015 use paths are root-relative");
}

#[test]
fn preludes_primitives_and_shadowing() {
    let w = lib("pub mod prelude { pub mod v1 { pub struct Pre; pub fn pre_fn() {} pub enum Option { Some, None } } }
         #[prelude_import] use prelude::v1::*;
         pub struct u8;
         pub fn uses_u32(_: u32) {}
         pub mod inner { pub struct Local; }");
    assert_eq!(w.at("t", "", "Pre", T), "struct t::prelude::v1::Pre");
    assert_eq!(w.at("t", "inner", "Pre", T), "struct t::prelude::v1::Pre", "the prelude is seen everywhere");
    assert_eq!(w.at("t", "inner", "pre_fn", V), "fn t::prelude::v1::pre_fn");
    assert_eq!(w.at("t", "inner", "u32", T), "prim u32");
    assert_eq!(w.at("t", "", "u8", T), "struct t::u8", "an item named like a primitive shadows it");
    assert_eq!(w.at("t", "inner", "u8", T), "prim u8", "...only in its module");
    assert_eq!(w.at("t", "", "prelude::Pre", T), "none", "prelude names are not module members");
    assert_eq!(w.at("t", "inner", "Option::Some", V), "variant t::prelude::v1::Option::Some");
}

#[test]
fn injected_std_prelude_by_edition() {
    // A crate named `std` with the prelude module of its edition; user crates get `::std::prelude::rust_20xx::*`.
    let dir = common::tmp_dir("inject");
    let std_spec = concorde_resolve::harness::write_crate(
        &dir,
        "std",
        &[(
            "lib.rs",
            "pub mod prelude { pub mod rust_2018 { pub struct Old; } pub mod rust_2021 { pub struct New; pub use super::rust_2018::Old; } }
             #[macro_export] macro_rules! mac { () => {} }",
        )],
        2021,
        &[],
    );
    let mk = |name: &str, ed: u32| {
        let mut s = concorde_resolve::harness::write_crate(
            &dir,
            name,
            &[("lib.rs", "pub mod m { pub struct Z; }")],
            ed,
            &[("std", 0)],
        );
        s.no_core = false;
        s.no_std = false;
        s
    };
    let w = World::new(vec![std_spec, mk("u21", 2021), mk("u18", 2018)]);
    assert_eq!(w.at("u21", "m", "New", T), "struct std::prelude::rust_2021::New");
    assert_eq!(w.at("u21", "m", "Old", T), "struct std::prelude::rust_2018::Old");
    assert_eq!(w.at("u18", "m", "Old", T), "struct std::prelude::rust_2018::Old");
    assert_eq!(w.at("u18", "m", "New", T), "none", "the 2018 prelude has no `New`");
    assert_eq!(w.at("u21", "", "std::prelude::rust_2021::New", T), "struct std::prelude::rust_2021::New");
    assert_eq!(w.at("u21", "", "std::mac", M), "macro std::mac", "macro_export puts the macro in the crate root");
}

#[test]
fn macro_rules_names() {
    let w = lib("macro_rules! local { () => {} }
         #[macro_export] macro_rules! exported { () => {} }
         pub mod m { pub(crate) use crate::local; pub use crate::exported as again; }");
    assert_eq!(w.at("t", "", "exported", M), "macro t::exported");
    assert_eq!(w.at("t", "", "crate::exported", M), "macro t::exported");
    assert_eq!(w.at("t", "m", "local", M), "macro t::local", "`pub(crate) use name;` re-exports a macro_rules");
    assert_eq!(w.at("t", "m", "again", M), "macro t::exported");
}

#[test]
fn cfg_removes_items_and_modules() {
    let w = one_crate(
        "cfgt",
        &[
            (
                "lib.rs",
                "#[cfg(feature = \"nope\")] pub mod gone; pub mod here; #[cfg(unix)] pub struct U; #[cfg(windows)] pub struct U; #[cfg(any())] pub fn f() {}",
            ),
            ("here.rs", "pub struct H;"),
        ],
    );
    assert_eq!(w.at("cfgt", "", "here::H", T), "struct cfgt::here::H");
    assert_eq!(w.at("cfgt", "", "gone", T), "none");
    assert_eq!(w.at("cfgt", "", "U", T), "struct cfgt::U");
    assert_eq!(w.at("cfgt", "", "f", V), "none");
    assert_eq!(
        w.r.status.as_slice()[concorde_resolve::consts::st::DUPLICATES],
        0,
        "cfg'd-out duplicates do not collide"
    );
}

#[test]
fn duplicates_are_detected() {
    let w = lib("pub struct D; pub struct D; pub fn D() {}");
    assert_eq!(
        w.r.status.as_slice()[concorde_resolve::consts::st::DUPLICATES],
        3,
        "two types and, through the unit struct and the fn, three values"
    );
}

#[test]
fn file_modules_and_paths() {
    let w = one_crate(
        "files",
        &[
            ("lib.rs", "pub mod a; pub mod b { pub mod c; } #[path = \"weird.rs\"] pub mod w; pub use a::deep::D;"),
            ("a/mod.rs", "pub mod deep; pub struct A;"),
            ("a/deep.rs", "pub struct D;"),
            ("b/c.rs", "pub struct C; pub use super::super::a::A as FromAbove;"),
            ("weird.rs", "pub struct W;"),
        ],
    );
    assert_eq!(w.at("files", "", "D", T), "struct files::a::deep::D");
    assert_eq!(w.at("files", "b::c", "FromAbove", T), "struct files::a::A");
    assert_eq!(w.at("files", "", "w::W", T), "struct files::w::W");
}

#[test]
fn generics_and_self_in_headers() {
    let w = lib("pub trait Tr { type Item; fn get(&self) -> Self::Item; }
         pub struct S<T>(T);
         impl<T: Tr> S<T> { pub fn f(x: T::Item, y: <T as Tr>::Item) -> Self { loop {} } }");
    let headers: Vec<_> = w.r.paths();
    let text = |node: u32| {
        let (lo, hi) = (
            w.corpus.parsed.ast.tok_lo.as_slice()[node as usize] as usize,
            w.corpus.parsed.ast.tok_hi.as_slice()[node as usize] as usize,
        );
        (lo..hi).map(|t| w.corpus.parsed.tok_text(t)).collect::<Vec<_>>().join("")
    };
    let find = |s: &str| headers.iter().find(|p| text(p.0) == s).unwrap_or_else(|| panic!("no path {s}"));
    let show = |p: &(u32, u32, u32)| {
        format!(
            "{}{}",
            w.text(p.1),
            if p.2 & pf::REST_MASK != 0 { format!(" +{}", p.2 & pf::REST_MASK) } else { String::new() }
        )
    };
    let ti = show(find("T::Item"));
    assert!(
        ti.starts_with("ty_param t::{impl#") && ti.ends_with("::T +1"),
        "T is the impl's parameter, Item is left for later: {ti}"
    );
    assert!(show(find("Self")).starts_with("Self(alias"));
    assert!(show(find("Self::Item")).contains("+1"));
    assert_eq!(show(find("<TasTr>::Item")), "assoc_ty t::Tr::Item", "qualified path to an item of the trait");
    assert!(show(find("T")).starts_with("ty_param"));
}

#[test]
fn deterministic() {
    let src = "pub mod a { pub use crate::b::*; pub struct X; } pub mod b { pub use crate::a::X as Y; pub struct Z; } pub use a::*;";
    let w1 = lib(src);
    let w2 = lib(src);
    assert_eq!(w1.r.entries(), w2.r.entries());
    let (i1, i2) = (w1.r.imports(), w2.r.imports());
    assert_eq!(i1.iter().map(|i| i.res).collect::<Vec<_>>(), i2.iter().map(|i| i.res).collect::<Vec<_>>());
}

#[test]
fn cycles_and_unresolved_imports_terminate() {
    let w = lib(
        "pub mod a { pub use crate::b::*; } pub mod b { pub use crate::a::*; pub struct Real; } use nothing::here; pub use a::Real;",
    );
    assert_eq!(w.at("t", "", "Real", T), "struct t::b::Real", "glob cycles resolve");
    assert_eq!(w.r.status.as_slice()[concorde_resolve::consts::st::UNRESOLVED], 1, "the missing import is reported");
}
