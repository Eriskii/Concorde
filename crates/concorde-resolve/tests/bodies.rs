//! Paths inside bodies: locals and their scopes, block items and `use`s, patterns, generics, shadowing.

mod common;
use common::{World, tmp_dir};
use concorde_resolve::bodies::BodyPath;
use concorde_resolve::consts::{pf, res};
use concorde_resolve::harness::{Corpus, Stack, write_crate};
use concorde_resolve::resolve_headers;

struct Bodies {
    w: World,
    paths: Vec<BodyPath>,
}

fn bodies(src: &str) -> Bodies {
    let dir = tmp_dir("bodies");
    bodies_of(vec![write_crate(&dir, "t", &[("lib.rs", src)], 2021, &[])])
}

/// The bodies of several crates (the last one is the one looked at).
fn bodies_of(crates: Vec<concorde_resolve::harness::CrateSpec>) -> Bodies {
    let stack = Stack::new().unwrap();
    let corpus = Corpus::build_opts(&stack, crates, true).unwrap();
    let r = resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let syms = corpus.symbols();
    let nodes = corpus.body_nodes();
    let paths =
        r.resolve_bodies(&stack.ctx, &corpus.input().arena, corpus.input().hygiene, &nodes, false).unwrap().paths();
    Bodies { w: World { stack, corpus, r, syms }, paths }
}

impl Bodies {
    fn text(&self, node: u32) -> String {
        let a = &self.w.corpus.parsed.ast;
        let (lo, hi) = (a.tok_lo.as_slice()[node as usize] as usize, a.tok_hi.as_slice()[node as usize] as usize);
        (lo..hi).map(|t| self.w.corpus.parsed.tok_text(t)).collect::<Vec<_>>().join("")
    }

    /// How the `nth` path whose text is `text` resolved: `local:NAME@line`-less text, or the def, or `none`.
    fn get(&self, text: &str, nth: usize) -> String {
        self.show(self.find(text, nth, false))
    }

    /// Like `get`, for identifier patterns (a binding, or a constant / unit constructor the name stands for).
    fn pat(&self, text: &str, nth: usize) -> String {
        self.show(self.find(text, nth, true))
    }

    fn find(&self, text: &str, nth: usize, pattern: bool) -> &BodyPath {
        let is_pat = |p: &&BodyPath| self.w.corpus.parsed.kind(p.node as usize) == concorde_syntax::ast::PAT_IDENT;
        self.paths
            .iter()
            .filter(|p| is_pat(p) == pattern && self.text(p.node) == text)
            .nth(nth)
            .unwrap_or_else(|| panic!("no {} #{nth} `{text}`", if pattern { "pattern" } else { "path" }))
    }

    fn show(&self, p: &BodyPath) -> String {
        let rest = p.flags & pf::REST_MASK;
        let base = match res::class(p.res) {
            res::LOCAL => {
                let n = res::payload(p.res);
                format!("local {}", self.w.name(self.w.corpus.parsed.ast.payload.as_slice()[n as usize]))
            }
            res::ERR => return "none".into(),
            _ if p.res == 0 => return "none".into(),
            _ => self.w.text(p.res),
        };
        if rest != 0 { format!("{base} +{rest}") } else { base }
    }

    /// The binding a use resolved to, as the source position of its pattern (for telling shadowed names apart).
    fn local_node(&self, text: &str, nth: usize) -> u32 {
        let p = self.find(text, nth, false);
        assert_eq!(res::class(p.res), res::LOCAL, "{text} #{nth} is not a local");
        res::payload(p.res)
    }
}

const PRELUDE: &str =
    "pub enum Option<T> { Some(T), None } pub use Option::*; pub struct Thing; impl Thing { pub fn new() {} }
    pub mod m { pub struct Item; pub fn free() {} } const GLOBAL: u8 = 1; pub trait Tr { type Item; } ";

#[test]
fn locals_params_and_shadowing() {
    let b = bodies(&format!("{PRELUDE} fn f(a: u8, (b, c): (u8, u8)) -> u8 {{ let x = a; let a = x; a }}"));
    assert_eq!(b.get("a", 0), "local a", "a parameter");
    let first_a = b.local_node("a", 0);
    let last_a = b.local_node("a", 1);
    assert_ne!(first_a, last_a, "the `let a` after the use shadows the parameter for later uses");
    assert_eq!(b.get("x", 0), "local x");
}

#[test]
fn let_binds_after_its_own_initialiser() {
    let b = bodies(&format!("{PRELUDE} fn f(x: u8) {{ let x = x; let y = x; }}"));
    // `let x = x`: the initialiser's `x` is the parameter, the next statement sees the new one.
    let init = b.local_node("x", 0);
    let later = b.local_node("x", 1);
    assert_ne!(init, later);
}

#[test]
fn block_scopes_end() {
    let b = bodies(&format!("{PRELUDE} fn f() {{ {{ let inner = 1; inner; }} inner; }}"));
    assert_eq!(b.get("inner", 0), "local inner");
    assert_eq!(b.get("inner", 1), "none", "out of scope after the block");
}

#[test]
fn match_arms_closures_for_and_if_let() {
    let b = bodies(&format!(
        "{PRELUDE} fn f(o: Option<u8>) {{
            match o {{ Some(z) if z > 0 => z, _ => 0 }};
            let cl = |p: u8| p;
            for i in 0..3 {{ i; }}
            if let Some(w) = o {{ w; }} else {{ w; }}
            while let Some(v) = o {{ v; }}
        }}"
    ));
    assert_eq!(b.get("Some", 0), "variant t::Option::Some", "constructor pattern resolves through the glob");
    assert_eq!(b.get("z", 0), "local z", "guard");
    assert_eq!(b.get("z", 1), "local z", "arm body");
    assert_eq!(b.pat("z", 0), "local z", "the binding itself");
    assert_eq!(b.get("p", 0), "local p", "closure parameter in the closure body");
    assert_eq!(b.get("i", 0), "local i", "for pattern in the loop body");
    assert_eq!(b.get("w", 0), "local w", "if let: the then block");
    assert_eq!(b.get("w", 1), "none", "...but not the else block");
    assert_eq!(b.get("v", 0), "local v", "while let");
}

#[test]
fn constants_and_unit_constructors_in_patterns() {
    let b = bodies(&format!(
        "{PRELUDE} fn f(v: u8, o: Option<u8>) {{ match v {{ GLOBAL => 1, other => other }}; match o {{ None => 0, Some(n) => n }} }}"
    ));
    assert_eq!(b.pat("GLOBAL", 0), "const t::GLOBAL", "a constant in a pattern is a path, not a binding");
    assert_eq!(b.pat("other", 0), "local other", "a fresh binding");
    assert_eq!(b.get("other", 0), "local other");
    assert_eq!(b.pat("None", 0), "variant t::Option::None", "a unit variant in a pattern is a path");
}

#[test]
fn block_items_and_block_uses() {
    let b = bodies(&format!(
        "{PRELUDE} fn f() {{
            struct Inner; fn helper() {{}}
            use crate::m::Item as Renamed;
            use crate::m::{{free}};
            helper(); let _i: Inner = Inner; let _r: Renamed; free();
        }}"
    ));
    assert_eq!(b.get("helper", 0), "fn t::f::helper");
    assert_eq!(b.get("Inner", 0), "struct t::f::Inner");
    assert_eq!(b.get("Inner", 1), "struct t::f::Inner", "the unit struct as a value");
    assert_eq!(b.get("Renamed", 0), "struct t::m::Item", "a block-level `use` with an alias");
    assert_eq!(b.get("free", 0), "fn t::m::free", "a name from a use group");
}

#[test]
fn struct_literal_base_is_a_value() {
    // The struct's path names a type; `..base` after it is an expression, here a local (it resolved in the type
    // namespace and failed) or a call.
    let b = bodies(&format!(
        "{PRELUDE} pub struct P {{ x: u8, y: u8 }} fn mk() -> P {{ P {{ x: 0, y: 0 }} }}
        fn f(base: P) -> P {{ let q = P {{ x: 1, ..base }}; P {{ y: q.y, ..mk() }} }}"
    ));
    assert_eq!(b.get("P", 1), "struct t::P", "the literal's path");
    assert_eq!(b.get("base", 0), "local base", "a path base");
    assert_eq!(b.get("P", 2), "struct t::P");
    assert_eq!(b.get("mk", 0), "fn t::mk", "inside an expression base");
}

#[test]
fn multi_segment_paths_and_generics() {
    let b = bodies(&format!(
        "{PRELUDE} fn f<T: Tr>(t: T) -> T::Item {{ let _x: Option<T> = None; Thing::new(); crate::m::free(); <T as Tr>::Item; loop {{}} }}"
    ));
    assert_eq!(b.get("Thing::new", 0), "struct t::Thing +1", "type-relative: the struct, one segment left");
    assert_eq!(b.get("crate::m::free", 0), "fn t::m::free");
    assert_eq!(b.get("T", 0), "ty_param t::f::T", "a generic parameter in a type inside the body");
}

#[test]
fn nested_items_have_their_own_scope() {
    let b = bodies(&format!("{PRELUDE} fn f(a: u8) {{ fn g(a: u8) -> u8 {{ a }} g(a); }}"));
    // Both `a`s are locals, bound by different parameters.
    let inner = b.local_node("a", 0);
    let outer = b.local_node("a", 1);
    assert_ne!(inner, outer);
}

#[test]
fn nested_fn_with_const_generic_and_for_loop() {
    let b = bodies(
        "pub struct NonZero<T>(T);
         #[inline]
         unsafe fn outer(x: *mut u8, bytes: NonZero<usize>) {
             unsafe fn chunks_of<const N: usize>(x: *mut [u8; N], chunks: NonZero<usize>) {
                 let chunks = 1;
                 for i in 0..chunks { unsafe { touch(&mut *x.add(i)) }; }
             }
             const CHUNK_SIZE: usize = 8;
             let _c = CHUNK_SIZE;
         }
         fn touch(_: &mut [u8; 1]) {}",
    );
    assert_eq!(b.get("CHUNK_SIZE", 0), "const t::outer::CHUNK_SIZE", "block constant");
    assert_eq!(b.get("x", 0), "local x", "parameter of the nested fn, used in its loop");
}

#[test]
fn block_local_names_in_the_headers_of_block_items() {
    // `impl<I: Iterator> SpecAdvanceBy for I` in `Iterator::advance_by`: the header names a trait of the same block.
    let src = format!(
        "{PRELUDE} pub struct Spec; fn f() {{
            trait Spec {{ fn s(&self); }}
            struct Local;
            impl Spec for Local {{ fn s(&self) {{}} }}
            struct Holder(Local);
            fn g(x: Local) -> Holder {{ Holder(x) }}
        }}"
    );
    let stack = Stack::new().unwrap();
    let dir = tmp_dir("block_headers");
    let corpus =
        Corpus::build_opts(&stack, vec![write_crate(&dir, "t", &[("lib.rs", &src)], 2021, &[])], true).unwrap();
    let r = resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let cpu = concorde_resolve::cpu::resolve_cpu(&corpus.input(), true);
    assert_eq!(r.paths(), cpu.paths, "header paths: kernel and CPU twin");
    let nodes = corpus.body_nodes();
    let arena = corpus.input().arena;
    let br = r.resolve_bodies(&stack.ctx, &arena, corpus.input().hygiene, &nodes, false).unwrap();
    r.merge_body_paths(&stack.ctx, &arena, &br).unwrap();
    let syms = corpus.symbols();
    let w = World { stack, corpus, r, syms };
    let a = &w.corpus.parsed.ast;
    let text = |n: u32| {
        let (lo, hi) = (a.tok_lo.as_slice()[n as usize] as usize, a.tok_hi.as_slice()[n as usize] as usize);
        (lo..hi).map(|t| w.corpus.parsed.tok_text(t)).collect::<Vec<_>>().join("")
    };
    let header: Vec<(String, String)> =
        w.r.paths()
            .iter()
            .filter(|p| ["Spec", "Local", "Holder"].contains(&text(p.0).as_str()))
            .map(|p| (text(p.0), if p.1 == 0 || res::class(p.1) == res::ERR { "none".into() } else { w.text(p.1) }))
            .collect();
    let want = [
        ("Spec", "trait t::f::Spec"),
        ("Local", "struct t::f::Local"),
        ("Local", "struct t::f::Local"),
        ("Local", "struct t::f::Local"),
        ("Holder", "struct t::f::Holder"),
    ];
    let want: Vec<(String, String)> = want.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
    assert_eq!(header, want, "the block's items, not the module's `Spec`");
}

/// A module declared in a body is a scope of its own (syn's `custom_keyword!` in thiserror's `mod kw` inside a fn):
/// the headers and bodies of its items see its items, `self` and `super` are relative to it, and the items of the
/// blocks around it are out of scope; the kernels equal the twin (the first, tiny GPU run of the changed kernel, GPU
/// safety rule 0).
#[test]
fn a_module_declared_in_a_body_is_its_own_scope() {
    let src = format!(
        "{PRELUDE} pub struct Tp; fn f() {{
            struct Outer;
            mod kw {{
                pub struct Tp(pub u8);
                pub fn mk(x: Tp) -> self::Tp {{ let y: Tp = x; y }}
                pub fn bad() -> Outer {{ loop {{}} }}
                pub mod deeper {{ pub fn up() -> super::Tp {{ loop {{}} }} }}
            }}
            fn g() -> Tp {{ Tp }}
        }}"
    );
    let stack = Stack::new().unwrap();
    let dir = tmp_dir("body_mod");
    let corpus =
        Corpus::build_opts(&stack, vec![write_crate(&dir, "t", &[("lib.rs", &src)], 2021, &[])], true).unwrap();
    let r = resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let nodes = corpus.body_nodes();
    let input = corpus.input();
    let br = r.resolve_bodies(&stack.ctx, &input.arena, input.hygiene, &nodes, false).unwrap();
    let tw = concorde_resolve::twin::resolve_bodies(
        &r,
        &concorde_resolve::twin::arena(&input.arena, input.hygiene),
        &nodes,
        1,
    );
    assert_eq!(br.off, tw.off);
    assert_eq!(br.recs, tw.recs);
    assert_eq!(br.status, tw.status);
    r.merge_body_paths(&stack.ctx, &input.arena, &br).unwrap();
    let body_recs = br.paths();
    let syms = corpus.symbols();
    let w = World { stack, corpus, r, syms };
    let a = &w.corpus.parsed.ast;
    let text = |n: u32| {
        let (lo, hi) = (a.tok_lo.as_slice()[n as usize] as usize, a.tok_hi.as_slice()[n as usize] as usize);
        (lo..hi).map(|t| w.corpus.parsed.tok_text(t)).collect::<Vec<_>>().join("")
    };
    let show = |r: u32| if r == 0 || res::class(r) == res::ERR { "none".to_string() } else { w.text(r) };
    let header: Vec<(String, String)> =
        w.r.paths()
            .iter()
            .filter(|p| ["Tp", "self::Tp", "super::Tp", "Outer"].contains(&text(p.0).as_str()))
            .map(|p| (text(p.0), show(p.1)))
            .collect();
    let want = [
        ("Tp", "struct t::f::kw::Tp"),
        ("self::Tp", "struct t::f::kw::Tp"),
        ("Tp", "struct t::f::kw::Tp"),
        ("Outer", "none"),
        ("super::Tp", "struct t::f::kw::Tp"),
        ("Tp", "struct t::Tp"),
    ];
    let want: Vec<(String, String)> = want.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
    assert_eq!(header, want, "the module's items, not the block's or the crate root's");
    // In `mk`'s body: `Tp` is the module's.
    let in_body: Vec<String> = body_recs.iter().filter(|p| text(p.node) == "Tp").map(|p| show(p.res)).collect();
    assert!(in_body.contains(&"struct t::f::kw::Tp".to_string()), "{in_body:?}");
}

#[test]
fn items_of_extern_blocks_in_a_block() {
    // `extern "Rust" { fn panic_impl(..) -> !; }` in `core::panicking::panic_fmt`, and core_arch's LLVM intrinsics.
    let b = bodies(&format!(
        "{PRELUDE} fn f() {{
            unsafe extern \"C\" {{ fn ext(x: u8) -> u8; static S: u8; }}
            unsafe {{ ext(S); }}
        }}
        fn g() {{ ext(0); }}"
    ));
    assert!(b.get("ext", 0).ends_with("ext"), "{}", b.get("ext", 0));
    assert!(b.get("S", 0).ends_with("S"), "{}", b.get("S", 0));
    assert_eq!(b.get("ext", 1), "none", "not outside the block");
}

#[test]
fn glob_imports_in_blocks() {
    let b = bodies(&format!(
        "{PRELUDE} pub enum E {{ A, B }} pub fn free() {{}}
        fn f(e: E) -> u8 {{
            use crate::m::*;
            free(); let _x: Item;
            {{ use E::*; match e {{ A => 0, B => 1 }} }}
        }}
        fn g() {{ let _y: Item; }}"
    ));
    assert_eq!(b.get("free", 0), "fn t::m::free", "the block's glob comes before the module's own `free`");
    assert_eq!(b.get("Item", 0), "struct t::m::Item");
    assert_eq!(b.pat("A", 0), "variant t::E::A", "a unit variant through a glob in the block, not a binding");
    assert_eq!(b.get("Item", 1), "none", "not outside the block");
}

#[test]
fn use_leaves_of_blocks_get_records() {
    let src = format!(
        "{PRELUDE} pub mod u {{ pub trait W {{ fn w(&self) {{}} }} impl W for u8 {{}} pub mod inner {{ pub trait Z {{}} }} }}
        fn f() {{
            use crate::u::W;
            use crate::u::inner::*;
            use crate::u::W as _;
            use crate::u::{{self as uu, inner::Z}};
            use crate::m::free;
            1u8.w();
        }}"
    );
    let b = bodies(&src);
    let leaf = |text: &str| {
        let p = b
            .paths
            .iter()
            .find(|p| {
                b.w.corpus.parsed.kind(p.node as usize) == concorde_syntax::ast::USE_TREE && b.text(p.node) == text
            })
            .unwrap_or_else(|| panic!("no record for the use leaf `{text}`"));
        b.show(p)
    };
    assert_eq!(leaf("crate::u::W"), "trait t::u::W");
    assert_eq!(leaf("crate::u::inner::*"), "mod t::u::inner", "a glob: the container");
    assert_eq!(leaf("crate::u::Was_"), "trait t::u::W", "imported as `_`: still the trait");
    assert_eq!(leaf("selfasuu"), "mod t::u", "a leaf of a group");
    assert_eq!(leaf("inner::Z"), "trait t::u::inner::Z");
    assert_eq!(leaf("crate::m::free"), "fn t::m::free", "the value namespace when the type namespace has nothing");
    let groups = b.paths.iter().filter(|p| b.text(p.node) == "crate::u::{selfasuu,inner::Z}").count();
    assert_eq!(groups, 0, "a group has no record of its own");
}

/// The kernels and the CPU twin agree on a small crate with block `use`s, globs and nested items (the first, tiny
/// GPU run of a changed body kernel, GPU safety rule 0).
#[test]
fn body_kernels_equal_the_twin_on_a_small_crate() {
    let src = format!(
        "{PRELUDE} pub mod u {{ pub trait W {{ fn w(&self) {{}} }} impl W for u8 {{}} pub mod inner {{ pub trait Z {{}} }} }}
        pub enum E {{ A, B }}
        fn f(e: E) -> u8 {{
            use crate::u::{{self, W, inner::*}};
            use crate::u::W as _;
            fn g() {{ use crate::m::free; free(); }}
            mod nested {{ use super::u::W; }}
            1u8.w();
            {{ use E::*; match e {{ A => 0, B => 1 }} }}
        }}"
    );
    let stack = Stack::new().unwrap();
    let dir = tmp_dir("bodies_twin");
    let corpus =
        Corpus::build_opts(&stack, vec![write_crate(&dir, "t", &[("lib.rs", &src)], 2021, &[])], true).unwrap();
    let r = resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let nodes = corpus.body_nodes();
    let input = corpus.input();
    let g = r.resolve_bodies(&stack.ctx, &input.arena, input.hygiene, &nodes, false).unwrap();
    let tw = concorde_resolve::twin::resolve_bodies(
        &r,
        &concorde_resolve::twin::arena(&input.arena, input.hygiene),
        &nodes,
        1,
    );
    assert_eq!(g.off, tw.off);
    assert_eq!(g.recs, tw.recs);
    assert_eq!(g.status, tw.status);
}

/// A block's `extern crate x as y;` binds `y` to that crate's root in the block (serde_derive's `const _: () = { extern
/// crate serde as _serde; impl _serde::Serialize for .. }`), and `extern crate self as me;` to the own crate's; the
/// kernels equal the twin (the first, tiny GPU run of the changed kernel, GPU safety rule 0).
#[test]
fn block_extern_crates_name_crate_roots() {
    let dir = tmp_dir("bodies_extern");
    let dep = write_crate(
        &dir,
        "dep",
        &[("lib.rs", "pub fn twice(x: u32) -> u32 { x * 2 } pub mod m { pub struct S; }")],
        2021,
        &[],
    );
    let src = format!(
        "{PRELUDE} const _: () = {{ extern crate dep as _dep; let _x: _dep::m::S; }};
        fn f() {{ extern crate dep as d; d::twice(2); let _s: d::m::S; {{ extern crate self as me; me::m::free(); }} }}
        fn not_here() {{ d::twice(3); }}"
    );
    let t = write_crate(&dir, "t", &[("lib.rs", &src)], 2021, &[("dep", 0)]);
    let b = bodies_of(vec![dep, t]);
    assert_eq!(b.get("_dep::m::S", 0), "struct dep::m::S");
    assert_eq!(b.get("d::twice", 0), "fn dep::twice");
    assert_eq!(b.get("d::m::S", 0), "struct dep::m::S");
    assert_eq!(b.get("me::m::free", 0), "fn t::m::free");
    assert!(!b.get("d::twice", 1).starts_with("fn "), "only in its block: {}", b.get("d::twice", 1));
    let input = b.w.corpus.input();
    let nodes = b.w.corpus.body_nodes();
    let g = b.w.r.resolve_bodies(&b.w.stack.ctx, &input.arena, input.hygiene, &nodes, false).unwrap();
    let tw = concorde_resolve::twin::resolve_bodies(
        &b.w.r,
        &concorde_resolve::twin::arena(&input.arena, input.hygiene),
        &nodes,
        1,
    );
    assert_eq!(g.off, tw.off);
    assert_eq!(g.recs, tw.recs);
    assert_eq!(g.status, tw.status);
}

#[test]
fn a_failed_path_through_a_module_named_like_a_primitive_is_the_primitive() {
    // rustc's fallback: core's `mod char` is in scope, `char::is_whitespace` is the inherent fn of the type.
    let b = bodies(&format!(
        "{PRELUDE} pub mod char {{ pub fn helper() {{}} }}
        fn f() {{ char::is_whitespace; char::helper(); let _c: char; }}"
    ));
    assert_eq!(b.get("char::is_whitespace", 0), "prim char +1");
    assert_eq!(b.get("char::helper", 0), "fn t::char::helper", "found in the module: the module's");
    assert_eq!(b.get("char", 0), "prim char");
}

#[test]
fn the_trait_of_a_qualified_path_sees_block_uses() {
    let b = bodies(&format!(
        "{PRELUDE} pub mod p {{ pub trait Pointee {{ type Metadata; }} }}
        fn f<T: p::Pointee>() {{ use crate::p::Pointee; let _m: <T as Pointee>::Metadata; }}
        fn g<T: p::Pointee>() {{ let _m: <T as Pointee>::Metadata; }}"
    ));
    assert_eq!(b.get("<TasPointee>::Metadata", 0), "assoc_ty t::p::Pointee::Metadata");
    assert_eq!(b.get("<TasPointee>::Metadata", 1), "none", "no `use` in `g`");
}
