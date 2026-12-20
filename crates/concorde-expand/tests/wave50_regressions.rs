//! Wave 50 regression tests:
//! - Builtin derives on items named `__concorde_body` / `__concorde_crate` (eager, deferred, materialize, `parse_lazy_body_ro`).
//! - Edition 2021 vs 2024 `expr` / `expr_2021` and Edition 2024 `gen` in macro fragment matching.
//! - Edition 2015 `TokenFlags::WEAK` (`async`/`try`/`dyn`) in macro fragment matching.

mod support;

use concorde_expand::arena::k;
use concorde_expand::driver::{CrateInfo, ExpandInput, Expander};
use concorde_expand::expand::ExpandScratch;
use concorde_expand::parse::FragParser;
use concorde_expand::print::tokens_to_string;
use concorde_expand::syntax_glue::Syn;
use concorde_expand::tok::{Source, Symbols, Toks};
use concorde_lex::cpu::CpuLexer;

fn expand_snippet(code: &str, edition: u16, defer_bodies: bool) -> (Expander, Syn) {
    let bytes = code.as_bytes().to_vec();
    let fs = [0u32, bytes.len() as u32];
    let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
    let mut toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    concorde_lex::mark_edition(&toks.kind, &mut toks.flags, &toks.aux, edition);
    let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());

    let mut syn = Syn::new(1).unwrap();
    let parsed = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
    assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
    let arena = parsed.arena.into_arena();

    let mut ex = Expander::new(ExpandInput {
        toks,
        src: Source::new(bytes),
        syms,
        arena,
        crates: vec![CrateInfo {
            name: "testcrate".into(),
            edition,
            root: 0,
            cfg: Default::default(),
            env: vec![],
            deps: vec![],
        }],
    });
    ex.opts.defer_bodies = defer_bodies;
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    (ex, syn)
}

#[test]
fn builtin_derive_sentinel_collision_does_not_panic_or_corrupt() {
    let code = r#"
        #[derive(Clone, Debug, PartialEq, Default, Hash)]
        struct __concorde_body {
            __concorde_body: i32,
            __concorde_crate: u32,
        }

        #[derive(Clone, Debug, PartialEq, Default, Hash)]
        struct __concorde_crate<__concorde_body> {
            __concorde_crate: __concorde_body,
        }
    "#;
    for defer in [false, true] {
        let (mut ex, mut syn) = expand_snippet(code, 2024, defer);
        assert!(!ex.expansions.is_empty(), "expected derive expansions (defer={defer})");
        // Verify the derived impl headers still reference the user's struct names, never `$crate`.
        let mut combined = String::new();
        for e in &ex.expansions {
            combined.push_str(&tokens_to_string(&ex.toks, &ex.src, &ex.syms, e.lo as usize, e.hi as usize));
            combined.push('\n');
        }
        assert!(combined.contains("for __concorde_body"), "lost `__concorde_body` name in:\n{combined}");
        assert!(combined.contains("for __concorde_crate"), "lost `__concorde_crate` name in:\n{combined}");
        assert!(!combined.contains("for $crate"), "corrupted struct name into `$crate` in:\n{combined}");

        if defer {
            ex.syms.prepare(&ex.src);
            let leaves: Vec<u32> = (0..ex.arena.len())
                .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
                .map(|i| i as u32)
                .collect();
            assert!(!leaves.is_empty(), "expected deferred derive fn bodies");
            let mut scr = ExpandScratch::default();
            for &leaf in &leaves {
                let lb = ex.parse_lazy_body_ro(&mut syn, &mut scr, leaf).unwrap().expect("lazy body");
                assert!(lb.arena.len() > 1, "expected parsed lazy derive body");
            }
            let n = ex.materialize_bodies(&mut syn, &leaves).unwrap();
            assert_eq!(n, leaves.len());
            assert!(ex.syntax_errors.is_empty(), "materialized syntax errors: {:?}", ex.syntax_errors);
        }
    }
}

#[test]
fn edition_2021_expr_rejects_underscore_and_const_block_while_2024_accepts() {
    let code = r#"
        macro_rules! m {
            ($e:expr) => { const A: i32 = 1; };
            (_) => { const A: i32 = 2; };
            (const { $x:expr }) => { const A: i32 = 3; };
        }
        mod t1 { m!(_); }
        mod t2 { m!(const { 42 }); }
        mod t3 { m!(1 + 2); }
    "#;
    // Edition 2021: `expr` is `expr_2021`, so `_` hits arm 2 and `const { 42 }` hits arm 3.
    let (ex21, _) = expand_snippet(code, 2021, false);
    let outs21: Vec<String> = ex21
        .expansions
        .iter()
        .map(|e| tokens_to_string(&ex21.toks, &ex21.src, &ex21.syms, e.lo as usize, e.hi as usize))
        .collect();
    assert_eq!(outs21.len(), 3);
    assert!(outs21[0].contains("= 2"), "2021 `_` should match arm 2, got: {}", outs21[0]);
    assert!(outs21[1].contains("= 3"), "2021 `const {{ 42 }}` should match arm 3, got: {}", outs21[1]);
    assert!(outs21[2].contains("= 1"), "2021 `1 + 2` should match arm 1, got: {}", outs21[2]);

    // Edition 2024: `expr` matches `_`, `const { 42 }`, AND `gen move { 1 }`.
    let code24 = r#"
        macro_rules! m {
            ($e:expr) => { const A: i32 = 1; };
            (_) => { const A: i32 = 2; };
            (const { $x:expr }) => { const A: i32 = 3; };
        }
        macro_rules! m21 {
            ($e:expr_2021) => { const A: i32 = 1; };
            (_) => { const A: i32 = 2; };
        }
        mod t1 { m!(_); }
        mod t2 { m!(const { 42 }); }
        mod t3 { m!(gen move { 1 }); }
        mod t4 { m21!(_); }
    "#;
    let (ex24, _) = expand_snippet(code24, 2024, false);
    let outs24: Vec<String> = ex24
        .expansions
        .iter()
        .map(|e| tokens_to_string(&ex24.toks, &ex24.src, &ex24.syms, e.lo as usize, e.hi as usize))
        .collect();
    assert_eq!(outs24.len(), 4);
    assert!(outs24[0].contains("= 1"), "2024 `_` should match `$e:expr`, got: {}", outs24[0]);
    assert!(outs24[1].contains("= 1"), "2024 `const {{ 42 }}` should match `$e:expr`, got: {}", outs24[1]);
    assert!(outs24[2].contains("= 1"), "2024 `gen move {{ 1 }}` should match `$e:expr`, got: {}", outs24[2]);
    assert!(outs24[3].contains("= 2"), "2024 `expr_2021` should reject `_`, got: {}", outs24[3]);
}

#[test]
fn edition_2015_weak_keywords_match_as_idents_in_fragments() {
    let code = r#"
        macro_rules! e {
            ($x:expr, $y:expr) => { const OK: i32 = 1; };
        }
        macro_rules! t {
            ($a:ty, $b:ty) => { const OK: i32 = 2; };
        }
        mod m1 { e!(async + 1, try + 2); }
        mod m2 { t!(dyn, dyn Send + Sync); }
    "#;
    let (ex15, _) = expand_snippet(code, 2015, false);
    assert_eq!(ex15.expansions.len(), 2, "expected both 2015 macro calls to expand cleanly");
}

#[test]
fn cfg_select_turbofish_and_generic_type_arms_handle_inner_commas() {
    let code = r#"
        #[rustc_builtin_macro]
        macro_rules! cfg_select { () => {} }
        type Res<A, B> = cfg_select! {
            feature = "nope" => core::result::Result<A, B>,
            _ => core::option::Option<A>,
        };
        const fn inst_partition<T, F>() -> fn(&mut [T], &T, &mut F) -> usize {
            if true {
                cfg_select! {
                    feature = "optimize_for_size" => a::<T, F>,
                    _ => b::<T, F>,
                }
            } else {
                c::<T, F>
            }
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(code, 2024, false);
    ex.expand_header_types(&mut syn, 8).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    // Verify no unexpanded STMT_MACRO / E_MACRO / TY_MACRO remains.
    let mut expanded_text = String::new();
    for e in &ex.expansions {
        assert_ne!(e.root, concorde_expand::arena::NONE, "expected parsed expansion root");
        let r = e.root as usize;
        expanded_text.push_str(&tokens_to_string(
            &ex.toks,
            &ex.src,
            &ex.syms,
            ex.arena.tok_lo[r] as usize,
            ex.arena.tok_hi[r] as usize,
        ));
        expanded_text.push('\n');
    }
    assert!(expanded_text.contains("b::< T, F >"), "expected `b::<T, F>` expansion, got:\n{expanded_text}");
    assert!(expanded_text.contains("Option < A >"), "expected `Option<A>` expansion, got:\n{expanded_text}");
}

#[test]
fn concat_expands_nested_include_str_cfg_env_and_user_macros() {
    let dir = std::env::temp_dir().join(format!("concorde-concat-inc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.txt"), "hello ").unwrap();
    std::fs::write(dir.join("b.txt"), "world").unwrap();
    std::fs::write(dir.join("a.bin"), b"AB").unwrap();
    std::fs::write(dir.join("b.bin"), b"CD").unwrap();

    let code = r#"
        #[rustc_builtin_macro] macro_rules! concat { () => {} }
        #[rustc_builtin_macro] macro_rules! concat_bytes { () => {} }
        #[rustc_builtin_macro] macro_rules! include_str { () => {} }
        #[rustc_builtin_macro] macro_rules! include_bytes { () => {} }
        #[rustc_builtin_macro] macro_rules! env { () => {} }
        #[rustc_builtin_macro] macro_rules! cfg { () => {} }
        #[rustc_builtin_macro] macro_rules! stringify { () => {} }
        macro_rules! b_path { () => { "b.txt" }; }
        const S: &str = concat!(include_str!("a.txt"), include_str!(b_path!()), "-", env!("GREETING"), "-", cfg!(unix), "-", stringify!(ok));
        const B: &[u8] = concat_bytes!(include_bytes!("a.bin"), include_bytes!("b.bin"));
    "#;
    let bytes = code.as_bytes().to_vec();
    let fs = [0u32, bytes.len() as u32];
    let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
    let toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
    let mut syn = Syn::new(1).unwrap();
    let parsed = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
    assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
    let arena = parsed.arena.into_arena();

    let mut ex = Expander::new(ExpandInput {
        toks,
        src: Source::new(bytes),
        syms,
        arena,
        crates: vec![CrateInfo {
            name: "testcrate".into(),
            edition: 2024,
            root: 0,
            cfg: concorde_expand::cfg::CfgSet::from_lines(["unix"]),
            env: vec![("GREETING".into(), "hi".into())],
            deps: vec![],
        }],
    });
    ex.files = vec![concorde_expand::driver::FileMeta { path: dir.join("main.rs"), start: 0 }];
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == 91 && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 2, "expected 2 CONST_INIT leaves");
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let mut texts = Vec::new();
    for e in &ex.expansions {
        assert_ne!(e.root, concorde_expand::arena::NONE);
        let r = e.root as usize;
        texts.push(tokens_to_string(&ex.toks, &ex.src, &ex.syms, ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize));
    }
    assert!(texts.iter().any(|t| t == r#""hello world-hi-true-ok""#), "unexpected concat output: {texts:?}");
    assert!(texts.iter().any(|t| t == r#"b"ABCD""#), "unexpected concat_bytes output: {texts:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn edition_2024_rejects_gen_as_ident_while_2021_and_raw_gen_pass() {
    let parse_with_ed = |code: &str, ed: u16| {
        let bytes = code.as_bytes().to_vec();
        let fs = [0u32, bytes.len() as u32];
        let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
        let mut toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
        concorde_lex::mark_edition(&toks.kind, &mut toks.flags, &toks.aux, ed);
        let mut syn = Syn::new(1).unwrap();
        let p = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
        let a = p.arena.into_arena();
        let body = (0..a.len()).find(|&i| a.kind(i) == k::FN_BODY);
        let body_errs = if let Some(b) = body {
            let bp = syn
                .parse_fragments(
                    &toks,
                    a.tok_lo[b] as usize,
                    a.tok_hi[b] as usize,
                    &[a.tok_lo[b]],
                    &[concorde_expand::parse::ENTRY_BLOCK],
                )
                .unwrap();
            bp.errors
        } else {
            vec![]
        };
        (p.errors, body_errs)
    };

    // Edition 2024: `let gen = 42;` and `fn gen() {}` MUST be syntax errors.
    let (h24, b24) = parse_with_ed("fn main() { let gen = 42; }", 2024);
    assert!(!h24.is_empty() || !b24.is_empty(), "expected edition 2024 to reject `let gen = 42;`");
    let (h24_fn, _) = parse_with_ed("fn gen() {}", 2024);
    assert!(!h24_fn.is_empty(), "expected edition 2024 to reject `fn gen() {{}}`");

    // Edition 2024: `r#gen`, `gen fn`, and `gen move { yield 1; }` MUST parse cleanly.
    let (h24_raw, b24_raw) = parse_with_ed("fn r#gen() { let r#gen = 42; }", 2024);
    assert!(h24_raw.is_empty() && b24_raw.is_empty(), "2024 r#gen failed: {h24_raw:?} {b24_raw:?}");
    let (h24_kw, b24_kw) = parse_with_ed("gen fn f() { let _ = gen move { yield 1; }; }", 2024);
    assert!(h24_kw.is_empty() && b24_kw.is_empty(), "2024 gen kw failed: {h24_kw:?} {b24_kw:?}");

    // Edition 2021: `let gen = 42;` and `fn gen() {}` MUST parse cleanly.
    let (h21, b21) = parse_with_ed("fn gen() { let gen = 42; }", 2021);
    assert!(h21.is_empty() && b21.is_empty(), "2021 gen ident failed: {h21:?} {b21:?}");
}
