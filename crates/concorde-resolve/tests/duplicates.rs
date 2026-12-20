//! Regression tests for duplicate definition detection (`Resolved::duplicate_defs`, rustc E0428).

mod common;

use common::{World, crates, one_crate};
use concorde_resolve::consts::{NONE, NS_MACRO, NS_TYPE, NS_VALUE};
use concorde_resolve::harness::{Corpus, Stack, write_crate};
use concorde_resolve::{DuplicateDef, Hygiene, resolve_headers};

fn find_dups(w: &World) -> Vec<(String, u32, DuplicateDef)> {
    find_dups_from(w, 0)
}

fn find_dups_from(w: &World, first_crate: u32) -> Vec<(String, u32, DuplicateDef)> {
    let input = w.corpus.input();
    let aux = w.corpus.parsed.lex.aux.as_slice();
    w.r.duplicate_defs(&input.arena, input.hygiene, Some(aux), first_crate)
        .into_iter()
        .map(|d| (w.name(d.name), d.ns, d))
        .collect()
}

fn names_ns(src: &str) -> Vec<(String, u32)> {
    let w = one_crate("t", &[("lib.rs", src)]);
    find_dups(&w).into_iter().map(|(n, ns, _)| (n, ns)).collect()
}

#[test]
fn positive_duplicate_definitions() {
    assert_eq!(names_ns("fn main() {} fn main() {}"), vec![("main".into(), NS_VALUE)]);
    assert_eq!(names_ns("struct S; fn S() {}"), vec![("S".into(), NS_VALUE)]);
    assert_eq!(names_ns("struct S(i32); fn S() {}"), vec![("S".into(), NS_VALUE)]);
    // Unit/tuple struct colliding with itself is deduplicated across type+value namespaces.
    assert_eq!(names_ns("struct S; struct S;"), vec![("S".into(), NS_TYPE)]);
    assert_eq!(names_ns("struct S; struct S; fn S() {}"), vec![("S".into(), NS_TYPE), ("S".into(), NS_VALUE)]);
    assert_eq!(names_ns("enum E { A, A }"), vec![("A".into(), NS_TYPE)]);
    assert_eq!(names_ns("enum E { A, A() }"), vec![("A".into(), NS_TYPE)]);
    assert_eq!(names_ns("enum E { A, A {} }"), vec![("A".into(), NS_TYPE)]);
    assert_eq!(names_ns("mod m {} mod m {}"), vec![("m".into(), NS_TYPE)]);
    assert_eq!(names_ns("mod m { fn a() {} fn a() {} }"), vec![("a".into(), NS_VALUE)]);
    assert_eq!(names_ns("trait T { fn f(); fn f(); }"), vec![("f".into(), NS_VALUE)]);
    assert_eq!(names_ns("trait T { type A; type A; }"), vec![("A".into(), NS_TYPE)]);
    assert_eq!(names_ns("const C: i32 = 1; static C: i32 = 2;"), vec![("C".into(), NS_VALUE)]);
    assert_eq!(names_ns("macro m() {} macro m() {}"), vec![("m".into(), NS_MACRO)]);
    assert_eq!(names_ns("extern \"C\" { fn f(); } fn f() {}"), vec![("f".into(), NS_VALUE)]);
    assert_eq!(names_ns("pub fn r#pub() {} pub fn r#pub() {}"), vec![("pub".into(), NS_VALUE)]);
}

#[test]
fn out_of_line_file_module_and_inline_body_mod_duplicates() {
    // Out-of-line file module with duplicate defs inside `a.rs`.
    let w = one_crate("fmod", &[("lib.rs", "pub mod a;"), ("a.rs", "pub fn dup() {}\npub fn dup() {}\n")]);
    let got: Vec<_> = find_dups(&w).into_iter().map(|(n, ns, _)| (n, ns)).collect();
    assert_eq!(got, vec![("dup".into(), NS_VALUE)]);

    // Inline `mod` inside a function body (with bodies parsed into the arena).
    let stack = Stack::new().unwrap();
    let dir = std::env::temp_dir().join(format!("concorde-res-dups-body-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let spec = write_crate(&dir, "bmod", &[("lib.rs", "fn outer() { mod inner { fn x() {} fn x() {} } }\n")], 2021, &[]);
    let corpus = Corpus::build_opts(&stack, vec![spec], true).unwrap();
    let r = resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let w = World::of(stack, corpus, r);
    let got: Vec<_> = find_dups(&w).into_iter().map(|(n, ns, _)| (n, ns)).collect();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(got, vec![("x".into(), NS_VALUE)]);
}

#[test]
fn first_crate_filter_and_name_token_precision() {
    // Crate 0 has a duplicate, crate 1 has a duplicate; `first_crate = 1` reports only crate 1's.
    let w = crates(&[
        ("dep", &[("lib.rs", "pub fn a() {} pub fn a() {}")], 2021, &[]),
        ("top", &[("lib.rs", "#[inline] pub fn r#pub() {}\npub fn r#pub() {}\n")], 2021, &[("dep", 0)]),
    ]);
    let all = find_dups_from(&w, 0);
    assert_eq!(all.len(), 2);
    let top_only = find_dups_from(&w, 1);
    assert_eq!(top_only.len(), 1);
    assert_eq!(top_only[0].0, "pub");
    assert_eq!(top_only[0].2.krate, 1);
    // Verify `first_tok` points at the `r#pub` identifier, not `#[inline]` or `pub`.
    let d = top_only[0].2;
    let tok_lo = w.corpus.parsed.lex.lo.as_slice();
    let tok_hi = w.corpus.parsed.lex.hi.as_slice();
    let src = w.corpus.parsed.bytes.as_slice();
    let first_text = std::str::from_utf8(&src[tok_lo[d.first_tok as usize] as usize..tok_hi[d.first_tok as usize] as usize]).unwrap();
    let dup_text = std::str::from_utf8(&src[tok_lo[d.dup_tok as usize] as usize..tok_hi[d.dup_tok as usize] as usize]).unwrap();
    assert_eq!(first_text, "r#pub");
    assert_eq!(dup_text, "r#pub");
}

#[test]
fn negative_valid_same_names() {
    // Different namespaces: braced struct (type only) + fn (value), mod (type) + fn (value), struct + const.
    assert!(names_ns("struct S {} fn S() {}").is_empty());
    assert!(names_ns("mod foo {} fn foo() {}").is_empty());
    assert!(names_ns("struct T {} const T: i32 = 0;").is_empty());
    // Unnamed constants (`const _`).
    assert!(names_ns("const _: () = (); const _: () = ();").is_empty());
    // Textual `macro_rules!` may be redefined in one module (and `#[macro_export]` is skipped too).
    assert!(names_ns("macro_rules! m { () => {} } macro_rules! m { () => {} }").is_empty());
    assert!(
        names_ns("#[macro_export] macro_rules! m { () => {} } #[macro_export] macro_rules! m { () => {} }").is_empty()
    );
    // `#[cfg]`-excluded duplicates must not collide.
    assert!(names_ns("#[cfg(unix)] fn f() {} #[cfg(windows)] fn f() {}").is_empty());
    assert!(names_ns("#[cfg(any())] struct S; struct S;").is_empty());
    // `use`-vs-def (E0255) is excluded.
    assert!(names_ns("mod a { pub struct X; } use a::X; struct X;").is_empty());
    // Distinct modules do not collide.
    assert!(names_ns("mod a { fn f() {} } mod b { fn f() {} } fn f() {}").is_empty());
    // Explicit `extern crate core; extern crate std;` alongside injected synthetic entries.
    let w = World::std_user(&[("lib.rs", "extern crate core; extern crate std; pub fn ok() {}")]);
    assert!(find_dups(&w).is_empty(), "explicit extern crate std/core must not collide with synthetic entries");
}

#[test]
fn hygiene_opaque_macro2_vs_semi_transparent() {
    let w = one_crate("t", &[("lib.rs", "fn dup() {}\nfn dup() {}\n")]);
    let input = w.corpus.input();
    let aux = w.corpus.parsed.lex.aux.as_slice();
    let dups = w.r.duplicate_defs(&input.arena, None, Some(aux), 0);
    assert_eq!(dups.len(), 1);
    let (t1, t2) = (dups[0].first_tok as usize, dups[0].dup_tok as usize);
    let n_toks = aux.len().max(t1 + 1).max(t2 + 1);

    // 1. Two distinct opaque macro 2.0 contexts (ctx 1 and ctx 2, both opaque != NONE) -> NOT a duplicate.
    let mut tok_ctx = vec![0u32; n_toks];
    tok_ctx[t1] = 1;
    tok_ctx[t2] = 2;
    // ctx_crate layout: [crates (n_ctx), opaque_def (n_ctx)]
    let ctx_crate_opaque = vec![NONE, 0, 0, NONE, 42, 42];
    let tc_buf = w.stack.ctx.upload_slice(&tok_ctx).unwrap();
    let cc_buf = w.stack.ctx.upload_slice(&ctx_crate_opaque).unwrap();
    let hyg = Hygiene { tok_ctx: &tc_buf, ctx_crate: &cc_buf, n_ctx: 3 };
    assert!(
        w.r.duplicate_defs(&input.arena, Some(hyg), Some(aux), 0).is_empty(),
        "items from different opaque macro 2.0 invocations must not collide"
    );

    // 2. Same opaque context (two items inside one macro 2.0 expansion) -> STILL a duplicate.
    tok_ctx[t2] = 1;
    let tc_same = w.stack.ctx.upload_slice(&tok_ctx).unwrap();
    let hyg_same = Hygiene { tok_ctx: &tc_same, ctx_crate: &cc_buf, n_ctx: 3 };
    assert_eq!(
        w.r.duplicate_defs(&input.arena, Some(hyg_same), Some(aux), 0).len(),
        1,
        "two items in the same opaque expansion still collide"
    );

    // 3. Two distinct semi-transparent (`macro_rules!`) contexts (opaque_def == NONE) -> STILL a duplicate.
    tok_ctx[t2] = 2;
    let tc_semi = w.stack.ctx.upload_slice(&tok_ctx).unwrap();
    let cc_semi = w.stack.ctx.upload_slice(&[NONE, 0, 0, NONE, NONE, NONE]).unwrap();
    let hyg_semi = Hygiene { tok_ctx: &tc_semi, ctx_crate: &cc_semi, n_ctx: 3 };
    assert_eq!(
        w.r.duplicate_defs(&input.arena, Some(hyg_semi), Some(aux), 0).len(),
        1,
        "items from different macro_rules! expansions follow call-site hygiene and still collide"
    );
}

#[test]
fn std_graph_has_zero_false_positives() {
    let w = World::std_all();
    let dups = find_dups(&w);
    if !dups.is_empty() {
        let mut msg = format!("found {} duplicates in std_all:\n", dups.len());
        for (name, ns, d) in dups.iter().take(40) {
            let p1 = w.r.def_path(d.first_def, &|id| w.name(id));
            let p2 = w.r.def_path(d.dup_def, &|id| w.name(id));
            let k1 = concorde_resolve::consts::dk::NAMES[w.r.def(d.first_def).kind as usize];
            let k2 = concorde_resolve::consts::dk::NAMES[w.r.def(d.dup_def).kind as usize];
            msg.push_str(&format!(
                "  crate={} cont={} ns={} name=`{name}`: first=({k1} {p1}, d={}) dup=({k2} {p2}, d={})\n",
                d.krate, d.container, ns, d.first_def, d.dup_def
            ));
        }
        panic!("{msg}");
    }
}
