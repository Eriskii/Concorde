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

fn check(w: &World, cases: &[(&str, &str, &str, u32, &str)]) {
    for &(krate, module, path, ns, want) in cases {
        assert_eq!(w.at(krate, module, path, ns), want, "{krate}::{module} `{path}` (ns={ns})");
    }
}

#[test]
fn simple_renamed_and_group_imports() {
    let w = lib("pub mod a { pub struct S; pub fn f() {} pub mod b { pub struct Deep; } }
         use a::S;
         use a::f as g;
         use a::{b::Deep, b};
         use a::b::{self as bb};
         pub mod user { pub use crate::S as Renamed; }");
    check(&w, &[
        ("t", "", "S", T, "struct t::a::S"),
        ("t", "", "S", V, "struct t::a::S"),
        ("t", "", "g", V, "fn t::a::f"),
        ("t", "", "f", V, "none"),
        ("t", "", "Deep", T, "struct t::a::b::Deep"),
        ("t", "", "b", T, "mod t::a::b"),
        ("t", "", "bb", T, "mod t::a::b"),
        ("t", "user", "Renamed", T, "struct t::a::S"),
    ]);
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
    check(&w, &[
        ("t", "m", "A", T, "struct t::m::A"),
        ("t", "m", "B", T, "struct t::src::B"),
        ("t", "m", "Private", T, "none"),
        ("t", "n", "same", V, "fn t::src::same"),
        ("t", "n", "A", T, "struct t::src::A"),
        ("t", "child::inner", "Hidden", T, "struct t::child::Hidden"),
        ("t", "child::inner", "secret", V, "fn t::child::secret"),
    ]);
    let q = w.ask_in(w.module("t", "n"), "same", V, concorde_resolve::consts::NONE);
    assert!(q.flags & pf::AMBIGUOUS != 0, "glob/glob ambiguity is reported");
}

#[test]
fn reexport_chains_and_visibility_clipping() {
    let w = lib("mod a { pub struct X; pub(crate) struct Y; }
         mod b { pub use crate::a::X; pub use crate::a::Y; }
         mod c { pub use crate::b::X; pub use crate::b::Y; }
         pub mod d { pub use crate::c::X; pub use crate::c::Y; }
         pub mod e { pub use crate::d::X as Far; }");
    check(&w, &[("t", "e", "Far", T, "struct t::a::X"), ("t", "d", "Y", T, "struct t::a::Y")]);
    // `pub use` of a pub(crate) item is only visible in the crate: the entry's visibility is clipped.
    let (r, d, y) = (&w.r, w.module("t", "d"), w.syms[&b"Y"[..]]);
    let e = r.entries().into_iter().find(|e| e.0 == d && e.2 == y && e.1 == T).unwrap();
    assert_eq!(r.vis_text(e.4, &|id| w.name(id)), "pub(in t)");
}

#[test]
fn path_roots() {
    let w = lib("pub struct R;
         pub mod a { pub struct A; pub mod b { pub struct B;
             pub use super::A as UpA; pub use super::super::R as UpUp; pub use crate::R as FromCrate;
             pub use self::inner::I; pub mod inner { pub struct I; } } }");
    check(&w, &[
        ("t", "a::b", "UpA", T, "struct t::a::A"),
        ("t", "a::b", "UpUp", T, "struct t::R"),
        ("t", "a::b", "FromCrate", T, "struct t::R"),
        ("t", "a::b", "I", T, "struct t::a::b::inner::I"),
        ("t", "a::b", "super::A", T, "struct t::a::A"),
        ("t", "a::b", "crate::a::b::B", T, "struct t::a::b::B"),
    ]);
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
    check(&w, &[
        ("t", "use_all", "Unit", T, "variant t::E::Unit"),
        ("t", "use_all", "Unit", V, "variant t::E::Unit"),
        ("t", "use_all", "Tuple", V, "variant t::E::Tuple"),
        ("t", "use_all", "Named", V, "none"),
        ("t", "use_all", "Named", T, "variant t::E::Named"),
        ("t", "use_some", "U", V, "variant t::E::Unit"),
        ("t", "", "Tup", V, "struct t::Tup"),
        ("t", "", "Named", V, "none"),
        ("t", "", "Tr::Out", T, "assoc_ty t::Tr::Out"),
        ("t", "", "Tr::f", V, "assoc_fn t::Tr::f"),
        ("t", "", "E::Tuple", V, "variant t::E::Tuple"),
        ("t", "", "E::new", V, "enum t::E +1"),
    ]);
}

#[test]
fn private_items_and_visibility_forms() {
    let w = lib("mod a { struct Priv; pub(crate) struct Crate; pub(super) struct Sup; pub(in crate::a) struct InA;
                 pub mod b { pub(in crate::a) struct InPath; pub(super) struct ToA; } }
         mod c { pub use crate::a::Crate; }
         mod d { pub use crate::a::Priv; }");
    check(&w, &[("t", "c", "Crate", T, "struct t::a::Crate"), ("t", "d", "Priv", T, "none")]);
    let entries = w.r.entries();
    for (m, name, want) in [
        ("a", "Priv", "pub(in t::a)"),
        ("a", "Crate", "pub(in t)"),
        ("a", "Sup", "pub(in t)"),
        ("a", "InA", "pub(in t::a)"),
        ("a::b", "InPath", "pub(in t::a)"),
        ("a::b", "ToA", "pub(in t::a)"),
    ] {
        let (c, id) = (w.module("t", m), w.syms[name.as_bytes()]);
        let got = entries.iter().find(|e| e.0 == c && e.2 == id && e.1 == T).map(|e| w.r.vis_text(e.4, &|i| w.name(i))).unwrap();
        assert_eq!(got, want, "{m}::{name}");
    }
}

#[test]
fn extern_crates_and_editions() {
    let w = crates(&[
        ("dep", &[("lib.rs", "pub struct D; pub mod m { pub fn f() {} } pub use self::m::f as g;")], 2021, &[]),
        ("c18", &[("lib.rs", "use dep::D; use ::dep::m; pub use dep::g; pub mod x { pub use dep::D as DD; }")], 2018, &[("dep", 0)]),
        ("c15", &[("lib.rs", "extern crate dep; use dep::D; use ::dep::m::f; mod y { use dep::D as Q; pub use dep::m; }")], 2015, &[("dep", 0)]),
    ]);
    check(&w, &[
        ("c18", "", "D", T, "struct dep::D"),
        ("c18", "", "m", T, "mod dep::m"),
        ("c18", "", "g", V, "fn dep::m::f"),
        ("c18", "x", "DD", T, "struct dep::D"),
        ("c15", "", "D", T, "struct dep::D"),
        ("c15", "", "f", V, "fn dep::m::f"),
        ("c15", "y", "Q", T, "struct dep::D"),
    ]);
}

#[test]
fn preludes_primitives_and_shadowing() {
    let w = lib("pub mod prelude { pub mod v1 { pub struct Pre; pub fn pre_fn() {} pub enum Option { Some, None } } }
         #[prelude_import] use prelude::v1::*;
         pub struct u8;
         pub fn uses_u32(_: u32) {}
         pub mod inner { pub struct Local; }");
    check(&w, &[
        ("t", "", "Pre", T, "struct t::prelude::v1::Pre"),
        ("t", "inner", "Pre", T, "struct t::prelude::v1::Pre"),
        ("t", "inner", "pre_fn", V, "fn t::prelude::v1::pre_fn"),
        ("t", "inner", "u32", T, "prim u32"),
        ("t", "", "u8", T, "struct t::u8"),
        ("t", "inner", "u8", T, "prim u8"),
        ("t", "", "prelude::Pre", T, "none"),
        ("t", "inner", "Option::Some", V, "variant t::prelude::v1::Option::Some"),
    ]);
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
        let mut s = concorde_resolve::harness::write_crate(&dir, name, &[("lib.rs", "pub mod m { pub struct Z; }")], ed, &[("std", 0)]);
        s.no_core = false;
        s.no_std = false;
        s
    };
    let w = World::new(vec![std_spec, mk("u21", 2021), mk("u18", 2018)]);
    check(&w, &[
        ("u21", "m", "New", T, "struct std::prelude::rust_2021::New"),
        ("u21", "m", "Old", T, "struct std::prelude::rust_2018::Old"),
        ("u18", "m", "Old", T, "struct std::prelude::rust_2018::Old"),
        ("u18", "m", "New", T, "none"),
        ("u21", "", "std::prelude::rust_2021::New", T, "struct std::prelude::rust_2021::New"),
        ("u21", "", "std::mac", M, "macro std::mac"),
    ]);
}

#[test]
fn macro_rules_names() {
    let w = lib("macro_rules! local { () => {} }
         #[macro_export] macro_rules! exported { () => {} }
         pub mod m { pub(crate) use crate::local; pub use crate::exported as again; }");
    check(&w, &[
        ("t", "", "exported", M, "macro t::exported"),
        ("t", "", "crate::exported", M, "macro t::exported"),
        ("t", "m", "local", M, "macro t::local"),
        ("t", "m", "again", M, "macro t::exported"),
    ]);
}

#[test]
fn cfg_removes_items_and_modules() {
    let w = one_crate(
        "cfgt",
        &[
            ("lib.rs", "#[cfg(feature = \"nope\")] pub mod gone; pub mod here; #[cfg(unix)] pub struct U; #[cfg(windows)] pub struct U; #[cfg(any())] pub fn f() {}"),
            ("here.rs", "pub struct H;"),
        ],
    );
    check(&w, &[
        ("cfgt", "", "here::H", T, "struct cfgt::here::H"),
        ("cfgt", "", "gone", T, "none"),
        ("cfgt", "", "U", T, "struct cfgt::U"),
        ("cfgt", "", "f", V, "none"),
    ]);
    assert_eq!(w.r.status.as_slice()[concorde_resolve::consts::st::DUPLICATES], 0, "cfg'd-out duplicates do not collide");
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

#[test]
fn opaque_macro2_header_paths_resolve_at_def_site_gpu_and_cpu() {
    let src = r#"
pub mod interpret {
    pub struct CtfeProvenance;
    pub enum MemoryKind<T> { Machine(T) }
    pub trait Machine {
        type Provenance;
        type MemoryKind;
        type Map;
        fn take(k: MemoryKind<Self::MemoryKind>) -> Self::Provenance;
    }
    pub mod machine {
        use super::{CtfeProvenance, MemoryKind};
        pub macro compile_time_machine() {}
    }
}
pub mod const_eval {
    pub enum MemoryKind { Heap }
    pub struct CompileTimeMachine;
    impl crate::interpret::Machine for CompileTimeMachine {
        type Provenance = CtfeProvenance;
        type MemoryKind = crate::const_eval::MemoryKind;
        type Map = MemoryKind<Self::MemoryKind>;
        fn take(k: MemoryKind<Self::MemoryKind>) -> CtfeProvenance { loop {} }
    }
}
"#;
    let w = lib(src);
    let ast = &w.corpus.parsed.ast;
    let head = ast.head.as_slice();
    let tok_lo = ast.tok_lo.as_slice();
    let tok_hi = ast.tok_hi.as_slice();
    let n_nodes = w.corpus.parsed.ast.n_nodes;
    let n_toks = w.corpus.parsed.lex.aux.as_slice().len();

    let macro2_node = (0..n_nodes)
        .find(|&i| (head[i] & 0xFFFF) as u16 == concorde_syntax::ast::MACRO2)
        .expect("macro2 def node") as u32;

    // Mark the header paths inside `impl Machine for CompileTimeMachine` that came from `compile_time_machine!`:
    // `CtfeProvenance` (not in scope at call site) and `MemoryKind` (shadowed by `const_eval::MemoryKind` at call site).
    let mut tok_ctx = vec![0u32; n_toks];
    let impl_node = (0..n_nodes)
        .find(|&i| (head[i] & 0xFFFF) as u16 == concorde_syntax::ast::IMPL)
        .expect("impl node");
    let impl_end = impl_node + ast.size.as_slice()[impl_node] as usize;
    for i in impl_node..impl_end {
        if (head[i] & 0xFFFF) as u16 == concorde_syntax::ast::TY_PATH {
            let (lo, hi) = (tok_lo[i] as usize, tok_hi[i] as usize);
            let s: String = (lo..hi).map(|t| w.corpus.parsed.tok_text(t)).collect();
            if s == "CtfeProvenance" || s == "MemoryKind<Self::MemoryKind>" {
                tok_ctx[lo] = 1;
            }
        }
    }
    let tc_buf = w.stack.ctx.upload_slice(&tok_ctx).unwrap();
    // ctx_crate layout: [crates (n_ctx = 2), opaque_def (n_ctx = 2)]
    let cc_buf = w
        .stack
        .ctx
        .upload_slice(&[concorde_resolve::consts::NONE, 0, concorde_resolve::consts::NONE, macro2_node])
        .unwrap();
    let mut input = w.corpus.input();
    input.hygiene = Some(concorde_resolve::Hygiene { tok_ctx: &tc_buf, ctx_crate: &cc_buf, n_ctx: 2 });

    let gpu = concorde_resolve::resolve_headers(&w.stack.ctx, &input).unwrap();
    let cpu = concorde_resolve::cpu::resolve_cpu(&input, true);
    let gpu_paths = gpu.paths();
    assert_eq!(gpu_paths, cpu.paths, "GPU and CPU top-level header def-site resolution must match bit-for-bit");

    let text = |node: u32| {
        let (lo, hi) = (tok_lo[node as usize] as usize, tok_hi[node as usize] as usize);
        (lo..hi).map(|t| w.corpus.parsed.tok_text(t)).collect::<String>()
    };
    let show = |res: u32| -> String {
        let name = |id: u32| w.corpus.sym_text(id);
        let d = concorde_resolve::consts::res::payload(res);
        let k = concorde_resolve::consts::dk::NAMES[gpu.def(d).kind as usize];
        format!("{k} {}", gpu.def_path(d, &name))
    };

    let mut saw_prov = 0;
    let mut saw_interpret_mk = 0;
    let mut saw_const_eval_mk = 0;
    for &(node, res, flags) in &gpu_paths {
        if (node as usize) < impl_node || (node as usize) >= impl_end {
            continue;
        }
        let s = text(node);
        if s == "CtfeProvenance" {
            assert_eq!(flags & pf::UNRESOLVED, 0, "CtfeProvenance must resolve at def site");
            assert_eq!(show(res), "struct t::interpret::CtfeProvenance");
            saw_prov += 1;
        } else if s == "MemoryKind<Self::MemoryKind>" {
            assert_eq!(flags & pf::UNRESOLVED, 0, "MemoryKind<..> must resolve at def site");
            assert_eq!(
                show(res),
                "enum t::interpret::MemoryKind",
                "def-site MemoryKind must beat call-site const_eval::MemoryKind shadow"
            );
            saw_interpret_mk += 1;
        } else if s == "crate::const_eval::MemoryKind" {
            assert_eq!(flags & pf::UNRESOLVED, 0);
            assert_eq!(show(res), "enum t::const_eval::MemoryKind");
            saw_const_eval_mk += 1;
        }
    }
    assert_eq!(saw_prov, 2, "expected CtfeProvenance in both type alias and fn return");
    assert_eq!(saw_interpret_mk, 2, "expected interpret::MemoryKind in both Map and take()");
    assert_eq!(saw_const_eval_mk, 1, "expected crate::const_eval::MemoryKind");
}

#[test]
fn leading_colons_extern_crate_self_alias_beats_local_mod_shadow() {
    // Regression for darling-0.24.1 `tests/custom_crate.rs`: `mod darling {}` shadows `darling` in the crate root,
    // while `use ::darling::{self as renamed_darling}` / `use ::darling as direct_alias` must resolve in the extern
    // prelude (not the local `mod darling {}`), matching on GPU (`imports.metal`), CPU (`imports.rs`), and Twin.
    let stack = concorde_resolve::harness::Stack::new().unwrap();
    let dir = common::tmp_dir("darling_custom_crate");
    let specs = vec![
        concorde_resolve::harness::write_crate(
            &dir,
            "darling",
            &[("lib.rs", "pub mod Error { pub fn mk() -> u32 { 42 } } pub struct Flag;")],
            2021,
            &[],
        ),
        concorde_resolve::harness::write_crate(
            &dir,
            "app",
            &[(
                "lib.rs",
                r#"
                mod darling {}
                use ::darling::{self as renamed_darling, Flag};
                use ::darling as direct_alias;
                const _: () = {
                    use renamed_darling as _darling;
                    pub fn f() -> u32 { _darling::Error::mk() }
                };
                "#,
            )],
            2021,
            &[("darling", 0)],
        ),
    ];
    let corpus = concorde_resolve::harness::Corpus::build_opts(&stack, specs, true).unwrap();
    let input = corpus.input();
    let gpu = concorde_resolve::resolve_headers(&stack.ctx, &input).unwrap();
    let cpu = concorde_resolve::cpu::resolve_cpu(&input, true);
    let gi = gpu.imports();
    assert_eq!(gi.len(), cpu.t.imports.len(), "GPU and CPU import count must match");
    for (k, im) in gi.iter().enumerate() {
        assert_eq!(im.res, cpu.t.import_res(k), "GPU and CPU import {k} must match bit-for-bit");
    }
    assert_eq!(gpu.paths(), cpu.paths, "GPU and CPU paths must match bit-for-bit");
    let w = World::of(stack, corpus, gpu);
    check(&w, &[
        ("app", "", "renamed_darling", T, "mod darling"),
        ("app", "", "direct_alias", T, "mod darling"),
        ("app", "", "Flag", T, "struct darling::Flag"),
        ("app", "", "renamed_darling::Error::mk", V, "fn darling::Error::mk"),
        ("app", "", "direct_alias::Error::mk", V, "fn darling::Error::mk"),
    ]);
    let head = w.corpus.parsed.ast.head.as_slice();
    let body_nodes: Vec<u32> = (0..head.len() as u32)
        .filter(|&i| (head[i as usize] & 0xFFFF) as u16 == concorde_syntax::ast::FN_BODY)
        .collect();
    let br = common::bodies_equal_twin(&w.r, &w.stack, &w.corpus, &body_nodes);
    let has_mk = br.recs.iter().any(|rec| {
        rec[2] & pf::UNRESOLVED == 0
            && concorde_resolve::consts::res::class(rec[1]) == concorde_resolve::consts::res::DEF
            && w.text(rec[1]) == "fn darling::Error::mk"
    });
    assert!(has_mk, "expected `_darling::Error::mk` inside `const _: ()` to resolve to `fn darling::Error::mk`");
}
