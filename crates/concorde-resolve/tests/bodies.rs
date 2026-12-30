//! Paths inside bodies: locals and their scopes, block items and `use`s, patterns, generics, shadowing.

mod common;
use common::{World, bodies_equal_twin, corpus, node_text, tmp_dir};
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
    let nodes = corpus.body_nodes();
    let paths =
        r.resolve_bodies(&stack.ctx, &corpus.input().arena, corpus.input().hygiene, &nodes, false).unwrap().paths();
    Bodies { w: World::of(stack, corpus, r), paths }
}

impl Bodies {
    fn text(&self, node: u32) -> String {
        node_text(&self.w.corpus, node)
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

fn assert_merged_headers(w: &World, names: &[&str], want: &[(&str, &str)], msg: &str) {
    let header: Vec<(String, String)> = w
        .r
        .paths()
        .iter()
        .filter(|p| names.contains(&node_text(&w.corpus, p.0).as_str()))
        .map(|p| {
            let r = if p.1 == 0 || res::class(p.1) == res::ERR { "none".into() } else { w.text(p.1) };
            (node_text(&w.corpus, p.0), r)
        })
        .collect();
    let want: Vec<(String, String)> = want.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
    assert_eq!(header, want, "{msg}");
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
fn type_lookup_precedes_const_argument_fallback() {
    let b = bodies(
        "type Byte = u8; fn make() -> Byte { 1 }
         struct List<T, const N: usize>([T; N]);
         fn f() {
             fn char() -> char { 'x' }
             let _ = |c: char| c;
             char();
             use make as Byte;
             const N: usize = 1;
             let _: List<Byte, N>;
             Byte();
             fn ValueOnly() {}
             let _: ValueOnly;
             let _: N;
             let _: List<Byte, N<>>;
             let _: List<Byte, N>;
         }",
    );
    bodies_equal_twin(&b.w.r, &b.w.stack, &b.w.corpus, &b.w.corpus.body_nodes());
    assert_eq!(b.get("char", 0), "prim char", "nested signature");
    assert_eq!(b.get("char", 1), "prim char", "closure annotation");
    assert_eq!(b.get("char", 2), "fn t::f::char");
    assert_eq!(b.get("Byte", 0), "ty_alias t::Byte", "a value import does not shadow a type");
    assert_eq!(b.get("Byte", 1), "fn t::make");
    assert_eq!(b.get("N", 0), "const t::f::N");
    assert_eq!(b.get("ValueOnly", 0), "none", "a function is not a type");
    assert_eq!(b.get("N", 1), "none", "a const argument cached as a value is not a type");
    assert_eq!(b.get("N<>", 0), "none", "only a bare identifier can be reinterpreted as a const");
    assert_eq!(b.get("N", 2), "const t::f::N");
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
    let corpus = corpus(&stack, &src, true);
    let r = resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let cpu = concorde_resolve::cpu::resolve_cpu(&corpus.input(), true);
    assert_eq!(r.paths(), cpu.paths, "header paths: kernel and CPU twin");
    let nodes = corpus.body_nodes();
    let arena = corpus.input().arena;
    let br = r.resolve_bodies(&stack.ctx, &arena, corpus.input().hygiene, &nodes, false).unwrap();
    r.merge_body_paths(&stack.ctx, &arena, &br).unwrap();
    let w = World::of(stack, corpus, r);
    assert_merged_headers(
        &w,
        &["Spec", "Local", "Holder"],
        &[
            ("Spec", "trait t::f::Spec"),
            ("Local", "struct t::f::Local"),
            ("Local", "struct t::f::Local"),
            ("Local", "struct t::f::Local"),
            ("Holder", "struct t::f::Holder"),
        ],
        "the block's items, not the module's `Spec`",
    );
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
    let corpus = corpus(&stack, &src, true);
    let r = resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let nodes = corpus.body_nodes();
    let br = bodies_equal_twin(&r, &stack, &corpus, &nodes);
    r.merge_body_paths(&stack.ctx, &corpus.input().arena, &br).unwrap();
    let body_recs = br.paths();
    let w = World::of(stack, corpus, r);
    assert_merged_headers(
        &w,
        &["Tp", "self::Tp", "super::Tp", "Outer"],
        &[
            ("Tp", "struct t::f::kw::Tp"),
            ("self::Tp", "struct t::f::kw::Tp"),
            ("Tp", "struct t::f::kw::Tp"),
            ("Outer", "none"),
            ("super::Tp", "struct t::f::kw::Tp"),
            ("Tp", "struct t::Tp"),
        ],
        "the module's items, not the block's or the crate root's",
    );
    // In `mk`'s body: `Tp` is the module's.
    let in_body: Vec<String> = body_recs
        .iter()
        .filter(|p| node_text(&w.corpus, p.node) == "Tp")
        .map(|p| if p.res == 0 || res::class(p.res) == res::ERR { "none".into() } else { w.text(p.res) })
        .collect();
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
    let corpus = corpus(&stack, &src, true);
    let r = resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    bodies_equal_twin(&r, &stack, &corpus, &corpus.body_nodes());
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
    bodies_equal_twin(&b.w.r, &b.w.stack, &b.w.corpus, &b.w.corpus.body_nodes());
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

#[test]
fn block_use_sees_block_local_items() {
    // `tracing_subscriber::filter::env::directive::Directive::parse`: a block-local `enum ParseState` followed by
    // `use ParseState::*;` (plus explicit `use ParseState::Start as S;` and a nested block). GPU == CPU twin!
    let src = format!(
        "{PRELUDE} fn parse(x: usize) -> usize {{
            enum ParseState {{ Start, LevelOrTarget {{ start: usize }}, Complete }}
            use ParseState::*;
            let state = Start;
            let _next = LevelOrTarget {{ start: x }};
            let _nested = {{
                use ParseState::Complete as Done;
                Done
            }};
            match state {{ Start => 0, LevelOrTarget {{ start }} => start, Complete => 1 }}
        }}"
    );
    let b = bodies(&src);
    assert_eq!(b.get("Start", 0), "variant t::parse::ParseState::Start");
    assert_eq!(b.get("LevelOrTarget", 0), "variant t::parse::ParseState::LevelOrTarget");
    assert_eq!(b.get("Done", 0), "variant t::parse::ParseState::Complete");
    assert_eq!(b.pat("Start", 0), "variant t::parse::ParseState::Start", "unit variant in pattern, not local");
    assert_eq!(b.pat("Complete", 0), "variant t::parse::ParseState::Complete", "unit variant in pattern, not local");
    assert_eq!(b.get("LevelOrTarget", 1), "variant t::parse::ParseState::LevelOrTarget");
    let leaf = b
        .paths
        .iter()
        .find(|p| {
            b.w.corpus.parsed.kind(p.node as usize) == concorde_syntax::ast::USE_TREE
                && b.text(p.node) == "ParseState::*"
        })
        .expect("use leaf record for `ParseState::*`");
    assert_eq!(b.show(leaf), "enum t::parse::ParseState");
    bodies_equal_twin(&b.w.r, &b.w.stack, &b.w.corpus, &b.w.corpus.body_nodes());
}

#[test]
fn chained_block_uses_resolve_relative_first_segment() {
    // `naga::proc::overloads::regular`: `use crate::proc::overloads; use overloads::regular::{Regular, ConclusionRule};`
    // plus a 2-hop chain and a block-local enum aliased via a block `use` then glob-imported. GPU == CPU twin!
    let src = format!(
        "{PRELUDE}
        pub mod proc {{
            pub mod overloads {{
                pub mod regular {{
                    pub struct Regular {{ pub x: u8 }}
                    pub struct ConclusionRule;
                }}
            }}
        }}
        fn overloads_fn() {{
            use crate::proc::overloads;
            use overloads::regular::{{Regular, ConclusionRule}};
            let _r = Regular {{ x: 1 }};
            let _c = ConclusionRule;
            {{
                use overloads::regular as reg;
                use reg::Regular as Reg2;
                let _r2 = Reg2 {{ x: 2 }};
            }}
            enum LocalState {{ Go }}
            use LocalState as LS;
            use LS::*;
            let _g = Go;
        }}"
    );
    let b = bodies(&src);
    assert_eq!(b.get("Regular", 0), "struct t::proc::overloads::regular::Regular", "use leaf");
    assert_eq!(b.get("Regular", 1), "struct t::proc::overloads::regular::Regular", "struct literal path");
    assert_eq!(b.get("ConclusionRule", 0), "struct t::proc::overloads::regular::ConclusionRule", "use leaf");
    assert_eq!(b.get("ConclusionRule", 1), "struct t::proc::overloads::regular::ConclusionRule", "value path");
    assert_eq!(b.get("Reg2", 0), "struct t::proc::overloads::regular::Regular", "2-hop aliased block use");
    assert_eq!(b.get("Go", 0), "variant t::overloads_fn::LocalState::Go", "glob through aliased local enum");
    bodies_equal_twin(&b.w.r, &b.w.stack, &b.w.corpus, &b.w.corpus.body_nodes());
}

#[test]
fn block_glob_use_skips_private_items_like_libc_c_enum_vis() {
    // `libc::macros::tests::c_enum_vis`: inside a fn body, `use priv1::*; use priv2::*;` must skip private
    // `priv1::PRIV_ON_1` (`u8`) and resolve `PRIV_ON_1` to public `priv2::PRIV_ON_1` (`u16`). GPU == CPU twin!
    let src = format!(
        "{PRELUDE}
        fn c_enum_vis() {{
            mod priv1 {{
                const PRIV_ON_1: u8 = 10;
                pub const PUB1: u8 = PRIV_ON_1 * 2;
            }}
            mod priv2 {{
                pub const PRIV_ON_1: u16 = 42;
                pub const PUB2: u16 = PRIV_ON_1 * 2;
            }}
            use priv1::*;
            use priv2::*;
            let _p1 = PUB1;
            let _p2 = PUB2;
            let _v = PRIV_ON_1;
        }}"
    );
    let b = bodies(&src);
    assert_eq!(b.get("PUB1", 0), "const t::c_enum_vis::priv1::PUB1");
    assert_eq!(b.get("PUB2", 0), "const t::c_enum_vis::priv2::PUB2");
    assert_eq!(b.get("PRIV_ON_1", 2), "const t::c_enum_vis::priv2::PRIV_ON_1");
    bodies_equal_twin(&b.w.r, &b.w.stack, &b.w.corpus, &b.w.corpus.body_nodes());
}

#[test]
fn resolve_block_value_and_item_value_distinguish_sibling_blocks() {
    use concorde_resolve::consts::{dk, slot};
    use concorde_resolve::twin::{resolve_block_value, resolve_item_value};

    let b = bodies(
        "const OUTER: usize = 9;
         fn f() {
             {
                 const N: usize = 1;
                 fn first() -> [u8; N] { [0; N] }
             }
             {
                 const N: usize = 2;
                 fn second() -> [u8; N] { [0; N] }
             }
             fn top() -> [u8; OUTER] { [0; OUTER] }
         }",
    );
    let inp = b.w.corpus.input();
    let arena = concorde_resolve::twin::arena(&inp.arena, inp.hygiene);
    let d0 = &b.w.r.d0.as_slice()[..b.w.r.n(slot::DEFS)];
    let sym_n = b.w.sym("N");
    let sym_outer = b.w.sym("OUTER");
    let def_of = |name: &str, kind: u32| -> Vec<u32> {
        let s = b.w.sym(name);
        d0.iter()
            .enumerate()
            .filter_map(|(i, row)| ((row[1] & 0xFF) == kind && row[2] == s).then_some(i as u32))
            .collect()
    };
    let const_ns = def_of("N", dk::CONST);
    assert_eq!(const_ns.len(), 2, "two sibling block const N defs");
    let first = def_of("first", dk::FN)[0];
    let second = def_of("second", dk::FN)[0];
    let top = def_of("top", dk::FN)[0];
    let outer = def_of("OUTER", dk::CONST)[0];

    let r1 = resolve_block_value(&b.w.r, &arena, first, sym_n).expect("first sees block 1 N");
    let r2 = resolve_block_value(&b.w.r, &arena, second, sym_n).expect("second sees block 2 N");
    assert_ne!(r1, r2, "sibling blocks must resolve to distinct const N defs");
    assert_eq!(res::payload(r1), const_ns[0]);
    assert_eq!(res::payload(r2), const_ns[1]);
    assert_eq!(resolve_block_value(&b.w.r, &arena, top, sym_outer), None, "OUTER is module-level, not block-local");

    assert_eq!(resolve_item_value(&b.w.r, &arena, first, [sym_n].into_iter()), Some(r1));
    assert_eq!(resolve_item_value(&b.w.r, &arena, second, [sym_n].into_iter()), Some(r2));
    assert_eq!(resolve_item_value(&b.w.r, &arena, top, [sym_outer].into_iter()), Some(res::def(outer)));
}

#[test]
fn nested_method_generic_shadows_outer_block_item_like_serde_json_visitor() {
    let b = bodies(
        "pub trait MapAccess { type Error; }
         pub trait DeVisitor { fn visit_map<M: MapAccess>(self, m: M) -> Result<(), M::Error>; }
         fn test_map() {
             struct Visitor<K, V>(K, V);
             impl<K, V> DeVisitor for Visitor<K, V> {
                 fn visit_map<Visitor: MapAccess>(self, _v: Visitor) -> Result<(), Visitor::Error> {
                     let _: Option<Visitor::Error> = None;
                     Ok(())
                 }
             }
         }",
    );
    // In `impl<K, V> DeVisitor for Visitor<K, V>`, `Visitor<K, V>` resolves to the block-local struct.
    assert!(
        b.get("Visitor<K,V>", 0).contains("struct"),
        "impl self ty should be struct Visitor: {}",
        b.get("Visitor<K,V>", 0)
    );
    // In `visit_map`'s signature (`_v: Visitor`, `Visitor::Error`) and body (`Option<Visitor::Error>`), the method's
    // generic type param `Visitor` must shadow the outer block's `struct Visitor`.
    assert!(b.get("Visitor", 0).contains("ty_param"), "param ty Visitor: {}", b.get("Visitor", 0));
    let sig_err = b.get("Visitor::Error", 0);
    assert!(sig_err.contains("ty_param") && sig_err.contains("+1"), "signature Visitor::Error: {sig_err}");
    let body_err = b.get("Visitor::Error", 1);
    assert!(body_err.contains("ty_param") && body_err.contains("+1"), "body Visitor::Error: {body_err}");
    bodies_equal_twin(&b.w.r, &b.w.stack, &b.w.corpus, &b.w.corpus.body_nodes());
}

#[test]
fn edition_2015_block_use_resolves_from_crate_root_like_bincode() {
    let dir = tmp_dir("bodies_ed2015_block_use");
    let src = "
        pub mod error {
            pub enum ErrorKind { InvalidUtf8Encoding }
        }
        pub use error::ErrorKind;
        pub mod de {
            pub mod read {
                pub fn decode() -> ::ErrorKind {
                    use ErrorKind;
                    ErrorKind::InvalidUtf8Encoding
                }
            }
        }
    ";
    let t = write_crate(&dir, "t", &[("lib.rs", src)], 2015, &[]);
    let b = bodies_of(vec![t]);
    assert_eq!(b.get("ErrorKind::InvalidUtf8Encoding", 0), "variant t::error::ErrorKind::InvalidUtf8Encoding");
    bodies_equal_twin(&b.w.r, &b.w.stack, &b.w.corpus, &b.w.corpus.body_nodes());
}

#[test]
fn wave135_edition_2015_root_extern_prelude_fallback_and_crate_root_shadowing() {
    let dir = tmp_dir("bodies_ed2015_root_extern_fallback");
    let dep = write_crate(
        &dir,
        "dep",
        &[("lib.rs", "pub mod option { pub enum Opt { Some, None } }")],
        2021,
        &[],
    );
    let shad = write_crate(&dir, "shad", &[("lib.rs", "pub struct FromExt;")], 2021, &[]);
    let src = "
        pub mod shad { pub struct FromRoot; }
        use ::dep::option::Opt as RootUseOpt;
        pub fn mk() -> ::dep::option::Opt {
            let _a: RootUseOpt = ::dep::option::Opt::None;
            let _b: ::shad::FromRoot = ::shad::FromRoot;
            ::dep::option::Opt::Some
        }
    ";
    let t = write_crate(&dir, "t", &[("lib.rs", src)], 2015, &[("dep", 0), ("shad", 1)]);
    let b = bodies_of(vec![dep, shad, t]);
    assert_eq!(b.get("::dep::option::Opt::Some", 0), "variant dep::option::Opt::Some");
    assert_eq!(b.get("::dep::option::Opt::None", 0), "variant dep::option::Opt::None");
    assert_eq!(b.get("RootUseOpt", 0), "enum dep::option::Opt");
    assert_eq!(b.get("::shad::FromRoot", 0), "struct t::shad::FromRoot");
    bodies_equal_twin(&b.w.r, &b.w.stack, &b.w.corpus, &b.w.corpus.body_nodes());
}
