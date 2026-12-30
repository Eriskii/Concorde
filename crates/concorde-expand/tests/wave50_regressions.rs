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
fn header_type_recursion_limit_only_rejects_ready_calls() {
    let code = r#"
        macro_rules! chain {
            ($last:ty) => { $last };
            ($head:ty, $($tail:ty),+) => { ($head, chain!($($tail),+)) };
        }
        type Nested = chain!(u8, u16, u32);
        type Deferred = waiting_for_host!();
    "#;
    let (mut ex, mut syn) = expand_snippet(code, 2024, false);
    let err = ex.expand_header_types(&mut syn, 2).unwrap_err();
    assert!(err.contains("recursion limit") && err.contains("chain!"), "{err}");

    let (mut ex, mut syn) = expand_snippet(code, 2024, false);
    ex.expand_header_types(&mut syn, 3).unwrap();
    let root = ex.expansions.last().unwrap().root as usize;
    let text = tokens_to_string(
        &ex.toks,
        &ex.src,
        &ex.syms,
        ex.arena.tok_lo[root] as usize,
        ex.arena.tok_hi[root] as usize,
    );
    assert_eq!(text.trim(), "u32");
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

fn multi_crate_pm(
    files: &[&str],
    crates: &[(&str, u16, usize, &[(&str, u16)])],
) -> (Expander, Syn) {
    let mut bytes = Vec::new();
    let mut fs = vec![0u32];
    for f in files {
        bytes.extend_from_slice(f.as_bytes());
        fs.push(bytes.len() as u32);
    }
    let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
    let toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
    let mut syn = Syn::new(2).unwrap();
    let starts: Vec<u32> = (0..files.len()).map(|i| out.file_token_start[i]).collect();
    let p = syn.parse(&toks, 0, toks.len(), &starts).unwrap();
    assert!(p.errors.is_empty(), "parse errors: {:?}", p.errors);
    let arena = p.arena.into_arena();
    let mut roots = vec![0u32];
    for _ in 1..files.len() {
        roots.push(arena.end(*roots.last().unwrap() as usize) as u32);
    }
    let crate_infos = crates
        .iter()
        .map(|&(name, edition, root_idx, deps)| CrateInfo {
            name: name.into(),
            edition,
            root: roots[root_idx],
            cfg: Default::default(),
            env: vec![],
            deps: deps.iter().map(|&(d, id)| (d.into(), id)).collect(),
        })
        .collect();
    let ex = Expander::new(ExpandInput {
        toks,
        src: Source::new(bytes),
        syms,
        arena,
        crates: crate_infos,
    });
    (ex, syn)
}

#[test]
fn derive_helper_shadows_attribute_proc_macro_like_typetag_serde() {
    use concorde_expand::procmacro::{ATTR, DERIVE, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text};
    use std::sync::{Arc, Mutex};

    let typetag_decls = vec![PmDecl { name: "serde".into(), kind: ATTR, index: 0, attrs: vec![] }];
    let serde_decls = vec![
        PmDecl { name: "Serialize".into(), kind: DERIVE, index: 1, attrs: vec!["serde".into()] },
        PmDecl { name: "Deserialize".into(), kind: DERIVE, index: 2, attrs: vec!["serde".into()] },
    ];
    let typetag_src = stub_text(&typetag_decls);
    let serde_src = stub_text(&serde_decls);
    let app_src = r#"
use serde_derive::{Serialize, Deserialize};

#[derive(Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Key {
    Str(u32),
    Num(i64),
}

#[serde(rename_all = "camelCase")]
#[derive(Serialize)]
pub struct Before {
    #[serde(default)]
    pub x: u32,
}

#[derive(Serialize)]
pub enum Disc {
    #[serde(rename = "x")]
    X = 1,
}

pub trait Dyn {}

#[typetag::serde]
impl Dyn for Key {}
"#;

    let (mut ex, mut syn) = multi_crate_pm(
        &[&typetag_src, &serde_src, app_src],
        &[
            ("typetag", 2021, 0, &[]),
            ("serde_derive", 2021, 1, &[]),
            ("app", 2021, 2, &[("typetag", 0), ("serde_derive", 1)]),
        ],
    );

    let counts = Arc::new(Mutex::new([0usize; 3]));
    struct Host(Arc<Mutex<[usize; 3]>>);
    impl PmHost for Host {
        fn expand(
            &mut self,
            index: u32,
            globals: [PmSpan; 3],
            _attr: Option<&[PmTok]>,
            input: &[PmTok],
            cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            self.0.lock().unwrap()[index as usize] += 1;
            match index {
                0 => {
                    // `typetag::serde` must ONLY be invoked on `impl Dyn for Key {}`, never on `Key`/`Before`/`Disc`.
                    assert!(
                        input.iter().any(|t| t.text == "impl"),
                        "typetag::serde invoked on non-impl item: {:?}",
                        input.iter().map(|t| t.text.as_str()).collect::<Vec<_>>()
                    );
                    Ok(PmOut { tokens: Ok(input.to_vec()), diags: vec![] })
                }
                1 | 2 => {
                    // `Serialize` / `Deserialize` must see their `#[serde(...)]` helper attribute intact.
                    assert!(
                        input.iter().any(|t| t.text == "serde"),
                        "derive {index} lost #[serde(..)] helper attribute"
                    );
                    let toks = cx.lex("", globals[1])?;
                    Ok(PmOut { tokens: Ok(toks), diags: vec![] })
                }
                _ => unreachable!(),
            }
        }
    }

    let mut pm_crates = concorde_cpu::FxMap::default();
    pm_crates.insert(0u16, typetag_decls);
    pm_crates.insert(1u16, serde_decls);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(Host(counts.clone())))), pm_crates);

    ex.start();
    ex.run(&mut syn, 32).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(*counts.lock().unwrap(), [1, 3, 1], "unexpected proc-macro invocation counts [typetag, Ser, De]");
}

#[test]
fn attr_macro_emitting_derive_and_same_named_helper_does_not_recurse_like_derive_where() {
    use concorde_expand::procmacro::{ATTR, DERIVE, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text};
    use std::sync::{Arc, Mutex};

    let dw_decls = vec![
        PmDecl { name: "derive_where".into(), kind: ATTR, index: 0, attrs: vec![] },
        PmDecl { name: "DeriveWhere".into(), kind: DERIVE, index: 1, attrs: vec!["derive_where".into()] },
        PmDecl { name: "derive_where_visited".into(), kind: ATTR, index: 2, attrs: vec![] },
    ];
    let dw_src = stub_text(&dw_decls);
    let app_src = r#"
use derive_where::derive_where;

#[derive(Clone)]
#[derive_where(PartialOrd, Ord)]
pub struct SpanData {
    #[derive_where(skip)]
    pub lo: u32,
}

#[derive_where::derive_where(PartialOrd)]
#[derive_where(Ord)]
pub struct Multi {
    pub x: u32,
}
"#;

    let (mut ex, mut syn) = multi_crate_pm(
        &[&dw_src, app_src],
        &[("derive_where", 2021, 0, &[]), ("app", 2021, 1, &[("derive_where", 0)])],
    );

    let counts = Arc::new(Mutex::new([0usize; 3]));
    struct Host(Arc<Mutex<[usize; 3]>>);
    impl PmHost for Host {
        fn expand(
            &mut self,
            index: u32,
            globals: [PmSpan; 3],
            attr: Option<&[PmTok]>,
            input: &[PmTok],
            cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            self.0.lock().unwrap()[index as usize] += 1;
            match index {
                0 => {
                    // Exact `derive-where-1.6.1` protocol: error if `derive_where_visited` is already on the item!
                    if input.iter().any(|t| t.text == "derive_where_visited") {
                        return Err("`#[derive_where(..)]` was already applied to this item before".into());
                    }
                    let args_str = attr
                        .unwrap_or(&[])
                        .iter()
                        .map(|t| t.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    let mut out = cx.lex(
                        &format!(
                            "#[derive(::derive_where::DeriveWhere)] #[derive_where({args_str})] \
                             #[::derive_where::derive_where_visited]"
                        ),
                        globals[1],
                    )?;
                    out.extend_from_slice(input);
                    Ok(PmOut { tokens: Ok(out), diags: vec![] })
                }
                1 => {
                    // `DeriveWhere` derive receives the item with `#[derive_where(...)]` intact.
                    assert!(
                        input.iter().any(|t| t.text == "derive_where"),
                        "DeriveWhere missing #[derive_where(..)] helper"
                    );
                    let toks = cx.lex("const _DW_OK: u32 = 1;", globals[1])?;
                    Ok(PmOut { tokens: Ok(toks), diags: vec![] })
                }
                2 => {
                    // Exact `derive-where-1.6.1` `derive_where_visited`: returns `input` unchanged
                    // (which still has `#[derive_where(..)]`, now WITHOUT `#[derive(::derive_where::DeriveWhere)]`!).
                    Ok(PmOut { tokens: Ok(input.to_vec()), diags: vec![] })
                }
                _ => unreachable!(),
            }
        }
    }

    let mut pm_crates = concorde_cpu::FxMap::default();
    pm_crates.insert(0u16, dw_decls);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(Host(counts.clone())))), pm_crates);

    ex.start();
    ex.run(&mut syn, 32).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(
        *counts.lock().unwrap(),
        [2, 2, 2],
        "expected [derive_where=2, DeriveWhere=2, derive_where_visited=2] with zero self-recursion"
    );
}

#[test]
fn macro_use_extern_crate_reexported_attr_shadows_builtin_derive_like_rustls_ffi() {
    use concorde_expand::procmacro::{ATTR, DERIVE, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text};
    use std::sync::{Arc, Mutex};

    let core_src = r#"
pub mod prelude {
    pub mod v1 {
        #[rustc_builtin_macro]
        pub macro derive($item:item) {}
    }
}
#[rustc_builtin_macro]
pub macro derive($item:item) {}
"#;
    let mra_pm_decls = vec![
        PmDecl { name: "derive".into(), kind: ATTR, index: 0, attrs: vec![] },
        PmDecl { name: "Custom".into(), kind: DERIVE, index: 1, attrs: vec!["custom".into()] },
    ];
    let mra_pm_src = stub_text(&mra_pm_decls);
    let mra_src = r#"
pub use ::macro_rules_attribute_proc_macro::derive;
pub use ::macro_rules_attribute_proc_macro::Custom;
"#;
    let app_src = r#"
mod error {
    macro_rules! ResultFromU32 {
        (
            $( #[$attr:meta] )*
            $pub:vis enum $NewType:ident {
                $($Item:ident = $Value:literal,)*
                $(,)?
            }
        ) => {
            impl From<u32> for $NewType {
                fn from(x: u32) -> Self {
                    match x {
                        $($Value => Self::$Item,)*
                        _ => Self::Ok,
                    }
                }
            }
        };
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, ResultFromU32!)]
    pub enum rustls_result {
        Ok = 7000,
    }
}

#[macro_use]
extern crate macro_rules_attribute;
"#;
    let filtered_app_src = r#"
#[macro_use(only_other)]
extern crate macro_rules_attribute;

#[derive(Clone)]
pub struct Plain {
    pub x: u32,
}
"#;

    let (mut ex, mut syn) = multi_crate_pm(
        &[core_src, &mra_pm_src, mra_src, app_src, filtered_app_src],
        &[
            ("core", 2021, 0, &[]),
            ("macro_rules_attribute_proc_macro", 2021, 1, &[]),
            ("macro_rules_attribute", 2021, 2, &[("core", 0), ("macro_rules_attribute_proc_macro", 1)]),
            ("app", 2021, 3, &[("core", 0), ("macro_rules_attribute", 2)]),
            ("filtered_app", 2021, 4, &[("core", 0), ("macro_rules_attribute", 2)]),
        ],
    );

    let counts = Arc::new(Mutex::new([0usize; 2]));
    struct Host(Arc<Mutex<[usize; 2]>>);
    impl PmHost for Host {
        fn expand(
            &mut self,
            index: u32,
            globals: [PmSpan; 3],
            attr: Option<&[PmTok]>,
            input: &[PmTok],
            cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            self.0.lock().unwrap()[index as usize] += 1;
            match index {
                0 => {
                    let attr = attr.unwrap_or(&[]);
                    assert!(
                        attr.iter().any(|t| t.text == "ResultFromU32"),
                        "macro_rules_attribute::derive invoked on unexpected item: {:?}",
                        attr.iter().map(|t| t.text.as_str()).collect::<Vec<_>>()
                    );
                    let mut out = cx.lex("ResultFromU32! {}", globals[1])?;
                    let close = out.pop().unwrap();
                    out.extend_from_slice(input);
                    out.push(close);
                    out.extend(cx.lex(
                        "#[::core::prelude::v1::derive(Debug, Clone, Copy, ::macro_rules_attribute::Custom)]",
                        globals[1],
                    )?);
                    out.extend_from_slice(input);
                    Ok(PmOut { tokens: Ok(out), diags: vec![] })
                }
                1 => {
                    let toks = cx.lex("", globals[1])?;
                    Ok(PmOut { tokens: Ok(toks), diags: vec![] })
                }
                _ => unreachable!(),
            }
        }
    }

    let mut pm_crates = concorde_cpu::FxMap::default();
    pm_crates.insert(1u16, mra_pm_decls);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(Host(counts.clone())))), pm_crates);

    ex.start();
    ex.run(&mut syn, 32).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(
        *counts.lock().unwrap(),
        [1, 1],
        "expected [macro_rules_attribute::derive=1, Custom=1] (filtered_app must not invoke derive)"
    );
    let mut expanded_text = String::new();
    for e in &ex.expansions {
        if e.root != concorde_expand::arena::NONE {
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
    }
    assert!(
        expanded_text.contains("impl From < u32 > for rustls_result"),
        "expected `impl From<u32> for rustls_result` expansion, got:\n{expanded_text}"
    );
}

#[test]
fn transparent_and_block_local_macro2_preserve_call_ctx_and_dollar_crate() {
    let code = r#"
pub struct Marker;

#[rustc_macro_transparency = "transparent"]
macro gate_diagnostic_attr($feat:ident) {{
    let _ = cx;
    let _ = $crate::Marker;
}}

fn check(cx: u32, mode: u32) {
    gate_diagnostic_attr!(diag_feat);

    macro malformed() {{
        let _ = cx;
        let _ = mode;
    }}
    macro or_malformed($($c:tt)*) {{
        malformed!();
        let _ = ($($c)*);
    }}
    or_malformed!(1);
}
"#;
    let (mut ex, mut syn) = expand_snippet(code, 2024, false);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 1);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);

    let cx_sym = ex.syms.find(&ex.src, b"cx").unwrap();
    let mode_sym = ex.syms.find(&ex.src, b"mode").unwrap();
    let mut saw_cx = 0usize;
    let mut saw_mode = 0usize;
    let mut saw_dollar_crate = 0usize;
    for e in &ex.expansions {
        let (lo, hi) = if e.lo < e.hi {
            (e.lo as usize, e.hi as usize)
        } else if e.root != concorde_expand::arena::NONE {
            let r = e.root as usize;
            (ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize)
        } else {
            continue;
        };
        for i in lo..hi {
            if ex.toks.kind[i] == concorde_expand::tok::kind::IDENT {
                if ex.toks.aux[i] == cx_sym {
                    assert_eq!(ex.toks.ctx[i], 0, "expected transparent `cx` to inherit call_ctx=0");
                    saw_cx += 1;
                } else if ex.toks.aux[i] == mode_sym {
                    assert_eq!(ex.toks.ctx[i], 0, "expected block-local `mode` to inherit call_ctx=0");
                    saw_mode += 1;
                } else if ex.toks.aux[i] == concorde_expand::tok::DOLLAR_CRATE {
                    assert!(
                        ex.hyg.dollar_crate_macro(ex.toks.ctx[i]).is_some(),
                        "expected `$crate` in transparent macro to retain defining-crate context"
                    );
                    saw_dollar_crate += 1;
                }
            }
        }
    }
    assert!(saw_cx >= 2, "expected `cx` in both gate_diagnostic_attr! and malformed!, saw {saw_cx}");
    assert!(saw_mode >= 1, "expected `mode` in malformed!, saw {saw_mode}");
    assert!(saw_dollar_crate >= 1, "expected `$crate` in gate_diagnostic_attr!, saw {saw_dollar_crate}");
}

#[test]
fn renamed_macro_rules_derive_expands_alongside_builtin_derives_like_all_variants() {
    let code = r#"
mod macros {
    pub(crate) trait AllVariants: Copy + 'static {
        const ALL_VARIANTS: &'static [Self];
    }

    macro_rules! AllVariantsDerive {
        derive() (
            $(#[$meta:meta])*
            $vis:vis enum $Type:ident {
                $(
                    $(#[$varmeta:meta])*
                    $Variant:ident $( = $value:literal )?
                ), *$(,)?
            }
        ) => {
            impl $crate::macros::AllVariants for $Type {
                const ALL_VARIANTS: &[$Type] = &[
                    $( $Type::$Variant, )*
                ];
            }
        };
    }

    pub(crate) use AllVariantsDerive as AllVariants;
}

use crate::macros::AllVariants;

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[derive(AllVariants)]
pub enum PrintKind {
    Cfg,
    Sysroot,
}
"#;
    let (ex, _syn) = expand_snippet(code, 2024, false);
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let mut expanded = String::new();
    for e in &ex.expansions {
        let (lo, hi) = if e.lo < e.hi {
            (e.lo as usize, e.hi as usize)
        } else if e.root != concorde_expand::arena::NONE {
            let r = e.root as usize;
            (ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize)
        } else {
            continue;
        };
        expanded.push_str(&tokens_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi));
        expanded.push('\n');
    }
    assert!(expanded.contains("PartialEq for PrintKind"), "missing PartialEq derive:\n{expanded}");
    assert!(expanded.contains("Clone for PrintKind"), "missing Clone derive:\n{expanded}");
    assert!(expanded.contains("ALL_VARIANTS"), "missing AllVariants derive:\n{expanded}");
}

#[test]
fn proc_macro_decls_finds_macros_emitted_by_attr_macro_like_proc_macro_hack() {
    use concorde_expand::procmacro::{ATTR, BANG, DERIVE, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text};
    use std::sync::{Arc, Mutex};

    let pm_crate_src = "pub mod bridge { pub mod client { pub struct Client; } }";
    let hack_decls = vec![PmDecl { name: "proc_macro_hack".into(), kind: ATTR, index: 0, attrs: vec![] }];
    let hack_src = stub_text(&hack_decls);
    let impl_src = r#"
use proc_macro_hack::proc_macro_hack;

#[proc_macro_hack]
pub fn langid(input: u32) -> u32 { input }
"#;

    let (mut ex, mut syn) = multi_crate_pm(
        &[pm_crate_src, &hack_src, impl_src],
        &[
            ("proc_macro", 2021, 0, &[]),
            ("proc_macro_hack", 2021, 1, &[]),
            ("unic_langid_macros_impl", 2021, 2, &[("proc_macro", 0), ("proc_macro_hack", 1)]),
        ],
    );

    struct Host;
    impl PmHost for Host {
        fn expand(
            &mut self,
            _index: u32,
            globals: [PmSpan; 3],
            _attr: Option<&[PmTok]>,
            _input: &[PmTok],
            cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            let toks = cx.lex(
                "#[proc_macro_derive(_proc_macro_hack_langid)] pub fn _proc_macro_hack_langid() {} \
                 #[proc_macro] pub fn proc_macro_hack_langid() {}",
                globals[1],
            )?;
            Ok(PmOut { tokens: Ok(toks), diags: vec![] })
        }
    }

    let mut pm_crates = concorde_cpu::FxMap::default();
    pm_crates.insert(1u16, hack_decls);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(Host))), pm_crates);

    ex.start();
    ex.run(&mut syn, 32).unwrap();
    let decls = ex.expand_proc_macro_decls(&mut syn, &[2]).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let names_kinds: Vec<(&str, u8)> = decls.iter().map(|(_, d)| (d.name.as_str(), d.kind)).collect();
    assert_eq!(names_kinds, vec![("_proc_macro_hack_langid", DERIVE), ("proc_macro_hack_langid", BANG)]);
}

#[test]
fn super_glob_sees_parent_module_private_use_over_dep_export_like_tracing_debug() {
    let log_src = r#"
#[macro_export]
macro_rules! debug {
    ($s:literal) => { let _ = $s; };
}
"#;
    let tracing_src = r#"
#[macro_export]
macro_rules! debug {
    (?$k:ident) => { let _ = $k; };
    ($s:literal) => { let _ = $s; };
}
"#;
    let app_src = r#"
mod print {
    use tracing::debug;
    mod pretty {
        use super::*;
        pub fn run(available_names: u32) {
            debug!("ok");
            debug!(?available_names);
        }
    }
}
"#;
    let (mut ex, mut syn) = multi_crate_pm(
        &[log_src, tracing_src, app_src],
        &[
            ("log", 2021, 0, &[]),
            ("tracing", 2021, 1, &[]),
            ("app", 2021, 2, &[("log", 0), ("tracing", 1)]),
        ],
    );
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 1);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(ex.expansions.len(), 2, "expected both debug! calls to expand");
}

#[test]
fn macro_generated_macro_rules_inherits_dollar_crate_like_proc_macro_hack() {
    use concorde_expand::procmacro::{DERIVE, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text};
    use std::sync::{Arc, Mutex};

    let impl_decls = vec![PmDecl { name: "_proc_macro_hack_langid".into(), kind: DERIVE, index: 0, attrs: vec![] }];
    let impl_stub = stub_text(&impl_decls);

    // Crate 1 (`unic_langid_macros`): re-exports the derive and defines `langid!` like `proc-macro-hack`.
    let wrapper_src = r#"
pub mod subtags {
    pub struct Language;
    impl Language { pub unsafe fn from_raw_unchecked(_: u64) -> Self { Self } }
}
pub use unic_langid_macros_impl::_proc_macro_hack_langid;

#[macro_export]
macro_rules! langid {
    ($($tt:tt)*) => {{
        #[derive($crate::_proc_macro_hack_langid)]
        enum ProcMacroHack { Value = (stringify! { $($tt)* }, 0).1 }
        proc_macro_call!()
    }};
}
"#;
    // Crate 2 (`rustc_errors`): calls `langid!("en-US")` inside a function body.
    let caller_src = r#"
use unic_langid_macros::langid;
fn format_fluent() {
    let _ = langid!("en-US");
}
"#;

    let (mut ex, mut syn) = multi_crate_pm(
        &[&impl_stub, wrapper_src, caller_src],
        &[
            ("unic_langid_macros_impl", 2021, 0, &[]),
            ("unic_langid_macros", 2021, 1, &[("unic_langid_macros_impl", 0)]),
            ("rustc_errors", 2021, 2, &[("unic_langid_macros", 1)]),
        ],
    );

    struct Host;
    impl PmHost for Host {
        fn expand(
            &mut self,
            _index: u32,
            globals: [PmSpan; 3],
            _attr: Option<&[PmTok]>,
            _input: &[PmTok],
            cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            let toks = cx.lex(
                "macro_rules! proc_macro_call { () => { unsafe { $crate::subtags::Language::from_raw_unchecked(1u64) } } }",
                globals[1],
            )?;
            Ok(PmOut { tokens: Ok(toks), diags: vec![] })
        }
    }

    let mut pm_crates = concorde_cpu::FxMap::default();
    pm_crates.insert(0u16, impl_decls);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(Host))), pm_crates);

    ex.start();
    ex.run(&mut syn, 32).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 2);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);

    // `proc_macro_call` was registered inside `rustc_errors` (crate 2), but its rule tokens came from `langid!`
    // (crate 1), so `$crate` inside `proc_macro_call!()`'s expansion must resolve to crate 1 (`unic_langid_macros`).
    let pmc_sym = ex.syms.find(&ex.src, b"proc_macro_call").unwrap();
    let pmc_id = ex.macros.iter().position(|m| m.name == pmc_sym).expect("proc_macro_call macro") as u32;
    assert_eq!(ex.macros[pmc_id as usize].crate_id, 1, "proc_macro_call must inherit unic_langid_macros crate_id=1");
    let pmc_exp = ex.expansions.iter().find(|e| e.macro_id == pmc_id).expect("proc_macro_call!() expansion");
    let r = pmc_exp.root as usize;
    let (lo, hi) = (ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize);
    let mut saw_dollar_crate = 0;
    for i in lo..hi {
        if ex.toks.kind[i] == concorde_expand::tok::kind::IDENT && ex.toks.aux[i] == concorde_expand::tok::DOLLAR_CRATE
        {
            let m = ex.hyg.dollar_crate_macro(ex.toks.ctx[i]).expect("dollar_crate_macro");
            assert_eq!(
                ex.macros[m as usize].crate_id, 1,
                "$crate in proc_macro_call!() must point to unic_langid_macros (crate 1), not rustc_errors (crate 2)"
            );
            saw_dollar_crate += 1;
        }
    }
    assert_eq!(saw_dollar_crate, 1, "expected `$crate` in proc_macro_call!() expansion");
}

#[test]
fn derive_default_uses_default_field_values_like_error_output_type() {
    let core_src = r#"
pub mod default {
    pub trait Default { fn default() -> Self; }
    #[rustc_builtin_macro]
    pub macro Default($item:item) {}
}
"#;
    let app_src = r#"
pub struct HumanReadableErrorType { pub short: bool, pub unicode: bool }
pub enum ColorConfig { Auto, Always, Never }

#[derive(core::default::Default)]
pub enum ErrorOutputType {
    #[default]
    HumanReadable {
        kind: HumanReadableErrorType = HumanReadableErrorType { short: false, unicode: false },
        color_config: ColorConfig = ColorConfig::Auto,
    },
    Json {
        pretty: bool,
    },
}

#[derive(core::default::Default)]
pub struct MixedDefaults {
    a: u32 = 42,
    b: bool,
}
"#;
    let (mut ex, mut syn) = multi_crate_pm(
        &[core_src, app_src],
        &[("core", 2024, 0, &[]), ("app", 2024, 1, &[("core", 0)])],
    );
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let mut derived = String::new();
    for &b in &leaves {
        for r in 0..ex.arena.len() {
            if ex.arena.parent[r] == b {
                derived.push_str(&tokens_to_string(
                    &ex.toks,
                    &ex.src,
                    &ex.syms,
                    ex.arena.tok_lo[r] as usize,
                    ex.arena.tok_hi[r] as usize,
                ));
                derived.push('\n');
            }
        }
    }
    assert!(
        derived.contains("kind : HumanReadableErrorType { short : false, unicode : false }"),
        "expected default field value for `kind`, got:\n{derived}"
    );
    assert!(
        derived.contains("color_config : ColorConfig::Auto"),
        "expected default field value for `color_config`, got:\n{derived}"
    );
    assert!(
        derived.contains("a : 42, b : $crate::default::Default::default()"),
        "expected mixed default field value + Default::default() for MixedDefaults, got:\n{derived}"
    );
}

#[test]
fn glob_reexported_module_prefix_resolves_macro_like_bevy_prelude_tracing() {
    let log_src = r#"
#[macro_export]
macro_rules! info {
    ($s:literal) => { let _ = $s; };
}
#[macro_export]
macro_rules! debug {
    ($s:literal) => { let _ = $s; };
}
"#;
    let tracing_src = r#"
#[macro_export]
macro_rules! info {
    ($k:ident = ?$v:expr, $s:literal) => { let _ = ($v, $s); };
    ($s:literal) => { let _ = $s; };
}
#[macro_export]
macro_rules! debug {
    ($k:ident = ?$v:expr, $s:literal) => { let _ = ($v, $s); };
    ($s:literal) => { let _ = $s; };
}
"#;
    let bevy_log_src = r#"
pub mod prelude {
    pub use tracing::{debug, info};
}
"#;
    let bevy_internal_src = r#"
pub use bevy_log as log;
pub mod prelude {
    pub use crate::log::prelude::*;
}
"#;
    let bevy_src = r#"
pub use bevy_internal::*;
"#;
    let app_src = r#"
use bevy::prelude::*;
fn begin(quest_id: u32, actor_id: u32) {
    info!(quest = ?quest_id, "Started character generation");
    debug!(actor = ?actor_id, "AI package");
}
"#;
    let (mut ex, mut syn) = multi_crate_pm(
        &[log_src, tracing_src, bevy_log_src, bevy_internal_src, bevy_src, app_src],
        &[
            ("log", 2021, 0, &[]),
            ("tracing", 2021, 1, &[]),
            ("bevy_log", 2021, 2, &[("tracing", 1)]),
            ("bevy_internal", 2021, 3, &[("bevy_log", 2)]),
            ("bevy", 2021, 4, &[("bevy_internal", 3)]),
            ("fnvrust", 2024, 5, &[("log", 0), ("bevy", 4)]),
        ],
    );
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 1);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(ex.expansions.len(), 2, "expected both tracing info! and debug! via bevy::prelude::* to expand");
}

#[test]
fn format_args_eagerly_expands_macro_template_like_crossterm_csi() {
    let core_src = r#"
#[rustc_builtin_macro]
#[macro_export]
macro_rules! concat { () => {}; }

#[rustc_builtin_macro]
#[macro_export]
macro_rules! format_args { () => {}; }

#[macro_export]
macro_rules! write {
    ($dst:expr, $($arg:tt)*) => {
        $dst.write_fmt($crate::format_args!($($arg)*))
    };
}
"#;
    let crossterm_src = r#"
#[macro_export]
macro_rules! csi {
    ($( $l:expr ),*) => { concat!("\x1B[", $( $l ),*) };
}

#[macro_export]
macro_rules! osc {
    ($( $l:expr ),*) => { concat!("\x1B]", $( $l ),*, "\x1B\\") };
}

macro_rules! val_mac {
    ($x:expr) => { ($x) + 1 };
}

struct Fmt;
impl Fmt {
    fn write_fmt(&mut self, _a: ()) {}
}

fn demo(f: &mut Fmt, a: u16, b: u16, dst: &str, txt: &str) {
    write!(f, csi!("{};{}H"), a + 1, b + 1);
    write!(f, osc!("52;{destination};{encoded_text}"), destination = dst, encoded_text = txt);
    write!(f, "outer: {}", core::format_args!(csi!("{}m"), val_mac!(a)));
}
"#;
    let (mut ex, mut syn) = multi_crate_pm(
        &[core_src, crossterm_src],
        &[("core", 2021, 0, &[]), ("crossterm", 2021, 1, &[("core", 0)])],
    );
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(ex.formats.len(), 3, "expected 3 expanded format_args records");
    use concorde_expand::builtins::format::Piece;
    assert_eq!(ex.formats[0].pieces[0], Piece::Lit("\x1B[".into()));
    assert_eq!(ex.formats[0].pieces.last(), Some(&Piece::Lit("H".into())));
    assert_eq!(ex.formats[1].pieces[0], Piece::Lit("\x1B]52;".into()));
    assert_eq!(ex.formats[1].pieces.last(), Some(&Piece::Lit("\x1B\\".into())));
    assert_eq!(ex.formats[2].pieces[0], Piece::Lit("outer: \x1B[".into()));
    assert_eq!(ex.formats[2].pieces.last(), Some(&Piece::Lit("m".into())));
}

#[test]
fn bevy_style_prelude_with_many_sibling_prelude_globs_resolves_tracing_info() {
    let log_src = r#"
#[macro_export]
macro_rules! info {
    ($s:literal) => { let _ = $s; };
}
#[macro_export]
macro_rules! debug {
    ($s:literal) => { let _ = $s; };
}
"#;
    let tracing_src = r#"
#[macro_export]
macro_rules! info {
    ($k:ident = ?$v:expr, $k2:ident = $v2:expr, $s:literal) => { let _ = ($v, $v2, $s); };
    ($s:literal) => { let _ = $s; };
}
#[macro_export]
macro_rules! debug {
    ($k:ident = ?$v:expr, $k2:ident = ?$v2:expr, $s:literal) => { let _ = ($v, $v2, $s); };
    ($s:literal) => { let _ = $s; };
}
"#;
    // Mirror `bevy_app` / `bevy_math` / `bevy_reflect`: 10 crate-root `pub use sub::*;` globs alongside
    // `pub mod prelude { ... }`. Without skipping module-prefix glob rewrites when a declared `mod` already exists,
    // `bevy_app::prelude::info` fans out `10^4 = 10,000` steps across `m0..m9`, exhausting `UseSeen::MAX_STEPS`
    // before `bevy_internal::prelude` ever reaches `crate::log::prelude::*`.
    let subcrate_src = r#"
mod m0 { pub struct S0; }
mod m1 { pub struct S1; }
mod m2 { pub struct S2; }
mod m3 { pub struct S3; }
mod m4 { pub struct S4; }
mod m5 { pub struct S5; }
mod m6 { pub struct S6; }
mod m7 { pub struct S7; }
mod m8 { pub struct S8; }
mod m9 { pub struct S9; }
pub use m0::*;
pub use m1::*;
pub use m2::*;
pub use m3::*;
pub use m4::*;
pub use m5::*;
pub use m6::*;
pub use m7::*;
pub use m8::*;
pub use m9::*;
pub mod prelude {
    pub use crate::S0;
}
"#;
    let bevy_log_src = r#"
pub mod prelude {
    pub use tracing::{debug, info};
}
"#;
    // Mirror `bevy_internal/src/prelude.rs`: 10 sibling `crate::<subcrate>::prelude::*` globs BEFORE
    // `crate::log::prelude::*`. Without exact suffix matching in `use_mod_match`, resolving
    // `crate::app::prelude::info` false-matched `bevy_internal::prelude`'s own globs, recursed to `depth == 8`,
    // and poisoned `log::prelude::*` in `seen` before unwinding.
    let bevy_internal_src = r#"
pub use bevy_app as app;
pub use bevy_ecs as ecs;
pub use bevy_input as input;
pub use bevy_math as math;
pub use bevy_platform as platform;
pub use bevy_reflect as reflect;
pub use bevy_shape as shape;
pub use bevy_time as time;
pub use bevy_transform as transform;
pub use bevy_utils as utils;
pub use bevy_log as log;
pub mod prelude {
    pub use crate::{
        app::prelude::*, ecs::prelude::*, input::prelude::*, math::prelude::*, platform::prelude::*,
        reflect::prelude::*, shape::prelude::*, time::prelude::*, transform::prelude::*,
        utils::prelude::*,
    };
    pub use crate::log::prelude::*;
}
"#;
    let bevy_src = r#"
pub use bevy_internal::*;
"#;
    let app_src = r#"
use bevy::prelude::*;
fn begin(quest_id: u32, actor_id: u32, editor_id: &str) {
    info!(quest = ?quest_id, stage = quest_id + 1, "Started character generation");
    debug!(actor = ?actor_id, package = ?editor_id, "AI package");
}
"#;
    let (mut ex, mut syn) = multi_crate_pm(
        &[
            log_src,
            tracing_src,
            subcrate_src,
            subcrate_src,
            subcrate_src,
            subcrate_src,
            subcrate_src,
            subcrate_src,
            subcrate_src,
            subcrate_src,
            subcrate_src,
            subcrate_src,
            bevy_log_src,
            bevy_internal_src,
            bevy_src,
            app_src,
        ],
        &[
            ("log", 2021, 0, &[]),
            ("tracing", 2021, 1, &[]),
            ("bevy_app", 2021, 2, &[]),
            ("bevy_ecs", 2021, 3, &[]),
            ("bevy_input", 2021, 4, &[]),
            ("bevy_math", 2021, 5, &[]),
            ("bevy_platform", 2021, 6, &[]),
            ("bevy_reflect", 2021, 7, &[]),
            ("bevy_shape", 2021, 8, &[]),
            ("bevy_time", 2021, 9, &[]),
            ("bevy_transform", 2021, 10, &[]),
            ("bevy_utils", 2021, 11, &[]),
            ("bevy_log", 2021, 12, &[("tracing", 1)]),
            (
                "bevy_internal",
                2021,
                13,
                &[
                    ("bevy_app", 2),
                    ("bevy_ecs", 3),
                    ("bevy_input", 4),
                    ("bevy_math", 5),
                    ("bevy_platform", 6),
                    ("bevy_reflect", 7),
                    ("bevy_shape", 8),
                    ("bevy_time", 9),
                    ("bevy_transform", 10),
                    ("bevy_utils", 11),
                    ("bevy_log", 12),
                ],
            ),
            ("bevy", 2021, 14, &[("bevy_internal", 13)]),
            ("fnvrust", 2024, 15, &[("log", 0), ("bevy", 14)]),
        ],
    );
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 1);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(ex.expansions.len(), 2, "expected tracing info! and debug! via 11-glob bevy::prelude::* to expand");
}

#[test]
fn wave53a_pm_hold_crates_quiescence_and_parallel_pm_prep_attrs_are_exact() {
    use concorde_expand::procmacro::{ATTR, BANG, DERIVE, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text};
    use std::sync::{Arc, Mutex};

    let pm_decls = vec![
        PmDecl { name: "tag".into(), kind: ATTR, index: 0, attrs: vec![] },
        PmDecl { name: "MyDerive".into(), kind: DERIVE, index: 1, attrs: vec![] },
        PmDecl { name: "bang".into(), kind: BANG, index: 2, attrs: vec![] },
    ];
    let pm_src = stub_text(&pm_decls);
    let host_src = r#"
macro_rules! make_host {
    ($name:ident) => {
        #[derive(Clone)]
        pub struct $name(pub u32);
    };
}
make_host!(HostItem);
"#;
    let mut app_src = String::from(
        r#"
use pm_crate::{tag, MyDerive, bang};

macro_rules! decl_const {
    ($name:ident, $v:expr) => { pub const $name: u32 = $v; };
}
decl_const!(DECL_A, 1);

bang!(const FROM_BANG: u32 = 7;);

#[derive(Clone, MyDerive)]
pub struct DerivedOne { pub x: u32 }

#[derive(MyDerive)]
pub struct DerivedTwo { pub y: u32 }

#[tag(outer_drop)]
pub mod consumed_mod {
    #[tag(inner_dead)]
    pub struct NeverExpanded;
}

pub fn with_body_macro() -> u32 {
    macro_rules! local_val { () => { 42u32 }; }
    macro_rules! mk_inner { () => { #[derive(Clone)] pub struct BodyDerived; }; }
    mk_inner!();
    let x = local_val!();
    x
}
"#,
    );
    // 10 more `#[tag]` items (11 live + 1 nested-dead = 12 total -> crosses parallel `pm_prep_attrs` >= 8 threshold),
    // including `#[derive(Clone)]` before `#[tag]` to cover `derives_before`.
    for i in 0..10 {
        app_src.push_str(&format!(
            "#[derive(Clone)]\n#[tag(n{i})]\npub struct Item{i} {{ pub f: u32 }}\n"
        ));
    }

    let run_once = || {
        let (mut ex, mut syn) = multi_crate_pm(
            &[&pm_src, host_src, &app_src],
            &[
                ("pm_crate", 2021, 0, &[]),
                ("host_lib", 2021, 1, &[]),
                ("app", 2021, 2, &[("pm_crate", 0), ("host_lib", 1)]),
            ],
        );

        let log = Arc::new(Mutex::new(Vec::<(u32, String)>::new()));
        struct Host(Arc<Mutex<Vec<(u32, String)>>>);
        impl PmHost for Host {
            fn expand(
                &mut self,
                index: u32,
                globals: [PmSpan; 3],
                attr: Option<&[PmTok]>,
                input: &[PmTok],
                cx: &mut dyn PmServices,
            ) -> Result<PmOut, String> {
                let tag = match index {
                    0 => attr
                        .unwrap_or(&[])
                        .iter()
                        .map(|t| t.text.as_str())
                        .collect::<Vec<_>>()
                        .join(""),
                    1 => input
                        .iter()
                        .skip_while(|t| t.text != "struct")
                        .nth(1)
                        .map(|t| t.text.clone())
                        .unwrap_or_default(),
                    2 => "bang".into(),
                    _ => unreachable!(),
                };
                self.0.lock().unwrap().push((index, tag.clone()));
                match index {
                    0 => {
                        assert_ne!(tag, "inner_dead", "nested #[tag] inside consumed item must not fire");
                        if tag == "outer_drop" {
                            let toks = cx.lex("pub const DROPPED_OK: u32 = 1;", globals[1])?;
                            Ok(PmOut { tokens: Ok(toks), diags: vec![] })
                        } else {
                            Ok(PmOut { tokens: Ok(input.to_vec()), diags: vec![] })
                        }
                    }
                    1 => {
                        let toks = cx.lex(&format!("const _DERIVE_{tag}: u32 = 1;"), globals[1])?;
                        Ok(PmOut { tokens: Ok(toks), diags: vec![] })
                    }
                    2 => Ok(PmOut { tokens: Ok(input.to_vec()), diags: vec![] }),
                    _ => unreachable!(),
                }
            }
        }

        let mut pm_crates = concorde_cpu::FxMap::default();
        pm_crates.insert(0u16, pm_decls.clone());
        ex.pm_setup(Arc::new(Mutex::new(Box::new(Host(log.clone())))), pm_crates);

        // Phase 1: hold program crate (`id >= 2`) while host crate expands.
        ex.pm_hold_crates(Some(2));
        ex.start();
        ex.run(&mut syn, 32).unwrap();
        assert!(log.lock().unwrap().is_empty(), "proc macros must not run while crate 2 is held");

        // Phase 2: release crate 2, hold proc-macro turns (`pm_hold(true)`), run declarative rounds + body expansion.
        ex.pm_hold_crates(None);
        ex.pm_hold(true);
        ex.run(&mut syn, 32).unwrap();
        // Second call immediately hits quiescence fast-exit.
        ex.run(&mut syn, 32).unwrap();
        let leaves: Vec<u32> = (0..ex.arena.len())
            .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
            .map(|i| i as u32)
            .collect();
        assert_eq!(leaves.len(), 2, "expected HostItem::clone + with_body_macro leaves");
        ex.expand_bodies(&mut syn, &leaves).unwrap();
        assert!(log.lock().unwrap().is_empty(), "proc macros must stay held while pm_hold(true)");

        // Phase 3: release `pm_hold(false)` -> parked `pm_call_pending`, `pm_derive_pending`, and parallel `pm_prep_attrs` all fire.
        ex.pm_hold(false);
        ex.run(&mut syn, 32).unwrap();
        assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
        assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);

        let events = log.lock().unwrap().clone();
        let texts: Vec<String> = ex
            .expansions
            .iter()
            .filter_map(|e| {
                let (lo, hi) = if e.lo < e.hi {
                    (e.lo as usize, e.hi as usize)
                } else if e.root != concorde_expand::arena::NONE {
                    let r = e.root as usize;
                    (ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize)
                } else {
                    return None;
                };
                Some(tokens_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi))
            })
            .collect();
        (events, texts)
    };

    let (events_a, texts_a) = run_once();
    let (events_b, texts_b) = run_once();
    assert_eq!(events_a, events_b, "proc-macro invocation log must be deterministic");
    assert_eq!(texts_a, texts_b, "expanded token outputs must be deterministic");

    let n_attr = events_a.iter().filter(|(k, _)| *k == 0).count();
    let n_derive = events_a.iter().filter(|(k, _)| *k == 1).count();
    let n_bang = events_a.iter().filter(|(k, _)| *k == 2).count();
    assert_eq!((n_attr, n_derive, n_bang), (11, 2, 1), "unexpected pm counts: {events_a:?}");
    let joined = texts_a.join("\n");
    assert!(joined.contains("DROPPED_OK"), "missing outer_drop expansion:\n{joined}");
    assert!(joined.contains("_DERIVE_DerivedOne") && joined.contains("_DERIVE_DerivedTwo"), "missing parked derives:\n{joined}");
    assert!(joined.contains("FROM_BANG"), "missing parked bang expansion:\n{joined}");
    assert!(joined.contains("42u32"), "missing body-local macro expansion:\n{joined}");
    assert!(joined.contains("for BodyDerived"), "quiescence skipped inner-block derive expansion:\n{joined}");
}

#[test]
fn wave53b_parallel_pm_stage_outputs_is_deterministic_with_new_syms_and_literals() {
    use concorde_expand::procmacro::{DERIVE, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text};
    use std::sync::{Arc, Mutex};

    let pm_decls = vec![PmDecl { name: "BigGen".into(), kind: DERIVE, index: 0, attrs: vec![] }];
    let pm_src = stub_text(&pm_decls);
    // 20 derived structs * ~300 output tokens each = ~6,000 tokens -> crosses parallel `pm_stage_outputs` >= 4096 threshold.
    let mut app_src = String::from("use pm_big::BigGen;\n");
    for i in 0..20 {
        app_src.push_str(&format!("#[derive(BigGen)]\npub struct Big{i} {{ pub v: i64 }}\n"));
    }

    let run_once = || {
        let (mut ex, mut syn) = multi_crate_pm(
            &[&pm_src, &app_src],
            &[("pm_big", 2021, 0, &[]), ("app", 2021, 1, &[("pm_big", 0)])],
        );
        struct Host;
        impl PmHost for Host {
            fn expand(
                &mut self,
                _index: u32,
                globals: [PmSpan; 3],
                _attr: Option<&[PmTok]>,
                input: &[PmTok],
                cx: &mut dyn PmServices,
            ) -> Result<PmOut, String> {
                let name = input
                    .iter()
                    .skip_while(|t| t.text != "struct")
                    .nth(1)
                    .map(|t| t.text.clone())
                    .unwrap();
                let mut code = format!("impl {name} {{\n");
                for k in 0..16 {
                    code.push_str(&format!(
                        "    pub fn r#gen_{name}_{k}<'a>(x: &'a i64) -> i64 {{ let _s = \"k{k}\"; *x + (-{k}i64) }}\n"
                    ));
                }
                code.push_str("}\n");
                let toks = cx.lex(&code, globals[1])?;
                Ok(PmOut { tokens: Ok(toks), diags: vec![] })
            }
        }
        let mut pm_crates = concorde_cpu::FxMap::default();
        pm_crates.insert(0u16, pm_decls.clone());
        ex.pm_setup(Arc::new(Mutex::new(Box::new(Host))), pm_crates);
        ex.start();
        ex.run(&mut syn, 16).unwrap();
        assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
        assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
        assert_eq!(ex.expansions.len(), 20);
        let texts: Vec<String> = ex
            .expansions
            .iter()
            .map(|e| tokens_to_string(&ex.toks, &ex.src, &ex.syms, e.lo as usize, e.hi as usize))
            .collect();
        (ex.toks.kind.clone(), ex.toks.flags.clone(), ex.toks.aux.clone(), ex.toks.lo.clone(), ex.toks.hi.clone(), texts)
    };

    let a = run_once();
    let b = run_once();
    assert_eq!(a.0, b.0, "toks.kind mismatch");
    assert_eq!(a.1, b.1, "toks.flags mismatch");
    assert_eq!(a.2, b.2, "toks.aux mismatch");
    assert_eq!(a.3, b.3, "toks.lo mismatch");
    assert_eq!(a.4, b.4, "toks.hi mismatch");
    assert_eq!(a.5, b.5, "expanded texts mismatch");
    assert!(a.5[0].contains("r#gen_Big0_0"), "missing raw ident in staged output: {}", a.5[0]);
    assert!(a.5[19].contains("r#gen_Big19_15"), "missing last staged output: {}", a.5[19]);
}

#[test]
fn local_mod_and_use_crate_log_shadow_extern_log_like_ort_sys() {
    let extern_log_src = r#"
#[macro_export]
macro_rules! debug {
    ($($t:tt)*) => { 100u32 };
}
"#;
    let ort_sys_build_src = r#"
mod log {
    macro_rules! debug {
        ($($t:tt)*) => { 1u32 };
    }
    macro_rules! warning {
        ($($t:tt)*) => { 2u32 };
    }
    pub(crate) use {debug, warning};
}

fn from_root() -> u32 {
    log::warning!("root");
    log::debug!("root")
}

mod static_link {
    use crate::log;

    pub fn link() -> u32 {
        log::warning!("missing lib");
        log::debug!("ok")
    }

    pub mod apple {
        use crate::log;

        pub fn framework() -> u32 {
            log::warning!("missing framework");
            log::debug!("apple")
        }
    }
}

mod global_escape {
    use crate::log;

    pub fn ext() -> u32 {
        ::log::debug!("extern")
    }
}

mod no_local_import {
    pub fn ext_default() -> u32 {
        log::debug!("extern")
    }

    pub fn block_shadow() -> u32 {
        use crate::log;
        log::warning!("block local")
    }
}
"#;
    let (mut ex, mut syn) = multi_crate_pm(
        &[extern_log_src, ort_sys_build_src],
        &[("log", 2021, 0, &[]), ("ort_sys_build", 2021, 1, &[("log", 0)])],
    );
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 6);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(ex.expansions.len(), 9, "expected all 9 log::* macro calls to expand");

    let outs: Vec<String> = ex
        .expansions
        .iter()
        .map(|e| {
            let r = e.root as usize;
            tokens_to_string(&ex.toks, &ex.src, &ex.syms, ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize)
        })
        .collect();
    // Order: from_root (warning=2, debug=1), static_link::link (warning=2, debug=1),
    // static_link::apple::framework (warning=2, debug=1), global_escape::ext (::log::debug=100),
    // no_local_import::ext_default (log::debug=100), no_local_import::block_shadow (warning=2).
    assert_eq!(
        outs,
        vec!["2u32", "1u32", "2u32", "1u32", "2u32", "1u32", "100u32", "100u32", "2u32"],
        "unexpected macro resolution outcomes"
    );
}

#[test]
fn aarch64_inline_asm_lzma_rust2_labels_const_scratch_and_bit_exact_words() {
    let code = r##"
#[rustc_builtin_macro]
macro_rules! asm { () => {} }

const SHIFT_BITS: u32 = 8;

unsafe fn decode_direct_bits_aarch64(
    mut range: u32,
    mut code: u32,
    mut pos: usize,
    count: u32,
    buf_ptr: *const u8,
    limit: usize,
) -> i32 {
    let mut result: i32 = 0;
    asm!(r#"
            // Setup constants
            mov    {top_value_reg:w}, #{top_value}

        2:
            // Calculate result = result << 1
            lsl    {result:w}, {result:w}, #1

            // Then, calculate the value for "bit == 1" case
            orr    {result_bit1:w}, {result:w}, #1

            // Normalize if range is below the top value
            cmp    {range:w}, {top_value_reg:w}
            b.hs   3f
            lsl    {code:w}, {code:w}, #{shift_bits}
            lsl    {range:w}, {range:w}, #{shift_bits}

            // To prevent reading past the buffer, we clamp the read index
            cmp    {pos}, {limit}
            csel   {clamped_pos}, {limit}, {pos}, hi

            // Read byte and update code using indexed addressing
            ldrb   {tmp:w}, [{buf_ptr}, {clamped_pos}]
            orr    {code:w}, {code:w}, {tmp:w}
            add    {pos}, {pos}, #1

        3:
            // Halve the range and check if code < new_range
            lsr    {range:w}, {range:w}, #1
            subs   {tmp:w}, {code:w}, {range:w}

            // Use CSEL to update code and result without branching
            csel   {code:w}, {tmp:w}, {code:w}, hs
            csel   {result:w}, {result_bit1:w}, {result:w}, hs

            // Decrement loop counter and loop
            subs   {count:w}, {count:w}, #1
            b.ne   2b
        "#,
        range = inout(reg) range,
        code = inout(reg) code,
        pos = inout(reg) pos,
        count = inout(reg) count => _,
        result = inout(reg) result,
        buf_ptr = in(reg) buf_ptr,
        limit = in(reg) limit,
        top_value_reg = out(reg) _,
        clamped_pos = out(reg) _,
        result_bit1 = out(reg) _,
        tmp = out(reg) _,
        top_value = const 0x0100_0000,
        shift_bits = const SHIFT_BITS,
        options(nostack, readonly, pure)
    );
    result
}
"##;
    let (mut ex, mut syn) = expand_snippet(code, 2021, false);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 1);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(ex.inline_asms.len(), 1, "expected 1 recorded InlineAsm");
    let asm = &ex.inline_asms[0];
    assert_eq!(asm.inputs.len(), 7, "expected 7 live inputs (x0..x6)");
    assert!(asm.inputs.iter().all(|i| i.reg < 8), "all live inputs must use x0..x7: {:?}", asm.inputs);
    let live_outs: Vec<_> = asm.outputs.iter().filter(|o| !o.discard).collect();
    assert_eq!(live_outs.len(), 4, "expected 4 live outputs (range, code, pos, result)");
    assert!(live_outs.iter().all(|o| o.reg < 8), "all live outputs must use x0..x7: {live_outs:?}");
    // Exact 18 ARM64 machine words verified against `clang -c -arch arm64` + `objdump -d`:
    assert_eq!(
        asm.insns,
        vec![
            0x52a0_2008, // mov  w8, #0x1000000
            0x531f_7884, // lsl  w4, w4, #1
            0x3200_008a, // orr  w10, w4, #0x1
            0x6b08_001f, // cmp  w0, w8
            0x5400_0102, // b.hs +8 (3f)
            0x5318_5c21, // lsl  w1, w1, #8
            0x5318_5c00, // lsl  w0, w0, #8
            0xeb06_005f, // cmp  x2, x6
            0x9a82_80c9, // csel x9, x6, x2, hi
            0x3869_68ab, // ldrb w11, [x5, x9]
            0x2a0b_0021, // orr  w1, w1, w11
            0x9100_0442, // add  x2, x2, #1
            0x5301_7c00, // lsr  w0, w0, #1
            0x6b00_002b, // subs w11, w1, w0
            0x1a81_2161, // csel w1, w11, w1, hs
            0x1a84_2144, // csel w4, w10, w4, hs
            0x7100_0463, // subs w3, w3, #1
            0x54ff_fe01, // b.ne -16 (2b)
        ]
    );
}

#[test]
fn include_eager_macro_path_and_empty_args_error() {
    let dir = std::env::temp_dir().join(format!("concorde-inc-eager-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("inc_item.rs"), "pub const INCLUDED_VAL: u32 = 42;").unwrap();

    // 1. `include!(my_path!())` in item position exercises `builtins_planned` eager fallback.
    let code = r#"
        #[rustc_builtin_macro] macro_rules! include { () => {} }
        #[rustc_builtin_macro] macro_rules! concat { () => {} }
        macro_rules! stem { () => { "inc_item" }; }
        include!(concat!(stem!(), ".rs"));
    "#;
    let bytes = code.as_bytes().to_vec();
    let fs = [0u32, bytes.len() as u32];
    let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
    let toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
    let mut syn = Syn::new(1).unwrap();
    let parsed = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
    assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
    let mut ex = Expander::new(ExpandInput {
        toks,
        src: Source::new(bytes),
        syms,
        arena: parsed.arena.into_arena(),
        crates: vec![CrateInfo {
            name: "testcrate".into(),
            edition: 2024,
            root: 0,
            cfg: Default::default(),
            env: vec![],
            deps: vec![],
        }],
    });
    ex.files = vec![concorde_expand::driver::FileMeta { path: dir.join("main.rs"), start: 0 }];
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let found_const = (0..ex.arena.len()).any(|i| {
        ex.arena.kind(i) == k::CONST
            && !ex.is_dead(i)
            && ex.syms.text(&ex.src, ex.arena.payload[i]) == b"INCLUDED_VAL"
    });
    assert!(found_const, "expected INCLUDED_VAL from eager include!(concat!(stem!(), \".rs\"))");

    // 2. `include!()` with zero arguments must report a diagnostic instead of panicking.
    let bad = r#"
        #[rustc_builtin_macro] macro_rules! include { () => {} }
        include!();
    "#;
    let bbytes = bad.as_bytes().to_vec();
    let bfs = [0u32, bbytes.len() as u32];
    let bout = CpuLexer::new(1).lex_blocking(&bbytes, &bfs).unwrap();
    let btoks = Toks::from_slices(bout.kind(), bout.flags(), bout.lo(), bout.hi(), bout.aux());
    let bsyms = Symbols::new(bout.sym_lo().to_vec(), bout.sym_hi().to_vec());
    let bparsed = syn.parse(&btoks, 0, btoks.len(), &[0]).unwrap();
    let mut ex_bad = Expander::new(ExpandInput {
        toks: btoks,
        src: Source::new(bbytes),
        syms: bsyms,
        arena: bparsed.arena.into_arena(),
        crates: vec![CrateInfo {
            name: "testcrate".into(),
            edition: 2024,
            root: 0,
            cfg: Default::default(),
            env: vec![],
            deps: vec![],
        }],
    });
    ex_bad.start();
    ex_bad.run(&mut syn, 32).unwrap();
    assert!(
        ex_bad.diags.iter().any(|d| d.msg.contains("include! takes 1 argument")),
        "expected clean diagnostic for empty include!(), got: {:?}",
        ex_bad.diags
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn raw_idents_through_macro_rules_and_concat_rejects_raw_bool() {
    let code = r#"
        macro_rules! make_fns {
            ($($name:ident),+) => {
                $(pub fn $name() -> u32 { 1 })+
            };
        }
        make_fns!(r#type, r#match, r#gen);
    "#;
    let (ex, _) = expand_snippet(code, 2024, false);
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let fn_names: Vec<String> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN && !ex.is_dead(i))
        .map(|i| String::from_utf8_lossy(ex.syms.text(&ex.src, ex.arena.payload[i])).into_owned())
        .collect();
    assert_eq!(fn_names, vec!["type", "match", "gen"]);

    // `concat!(r#true)` must reject the raw identifier instead of treating it as boolean literal `true`.
    let bad = r#"
        #[rustc_builtin_macro] macro_rules! concat { () => {} }
        const S: &str = concat!(r#true);
    "#;
    let (mut ex_bad, mut syn) = expand_snippet(bad, 2024, false);
    let leaves: Vec<u32> = (0..ex_bad.arena.len())
        .filter(|&i| ex_bad.arena.kind(i) == 91 && ex_bad.arena.size[i] == 1 && !ex_bad.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex_bad.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(
        ex_bad.diags.iter().any(|d| d.msg.contains("expected a literal")),
        "expected concat!(r#true) to fail with literal error, got: {:?}",
        ex_bad.diags
    );
}

#[test]
fn nested_macro_rules_dollar_escape_and_hygiene() {
    let code = r#"
        macro_rules! def_adder {
            ($mac:ident, $k:expr) => {
                macro_rules! $mac {
                    ($$x:expr) => {{
                        let tmp = $$x;
                        tmp + $k
                    }};
                }
            };
        }
        def_adder!(add_ten, 10);
        fn f() -> u32 {
            let tmp = 5;
            add_ten!(tmp)
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(code, 2024, false);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 1);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    // The `tmp` introduced by `add_ten!` must carry a distinct non-zero hygiene context from the caller's `tmp`.
    let mut pat_ctxs = Vec::new();
    for i in 0..ex.arena.len() {
        if ex.arena.kind(i) == concorde_syntax::ast::PAT_IDENT && !ex.is_dead(i) && ex.syms.text(&ex.src, ex.arena.payload[i]) == b"tmp" {
            pat_ctxs.push(ex.toks.ctx[ex.arena.tok_lo[i] as usize]);
        }
    }
    assert_eq!(pat_ctxs.len(), 2, "expected outer + macro-hygienic `tmp` bindings, got {pat_ctxs:?}");
    assert_eq!(pat_ctxs[0], 0, "caller `tmp` should have root hygiene context 0");
    assert_ne!(pat_ctxs[1], 0, "macro-introduced `tmp` must have non-zero hygiene context");
}

#[test]
fn reexported_macro_dollar_crate_resolves_to_defining_crate() {
    let src_a = r#"
        pub const FROM_A: u32 = 7;
        #[macro_export]
        macro_rules! orig {
            () => { pub const OUT: u32 = $crate::FROM_A; };
        }
    "#;
    let src_b = r#"
        pub use crate_a::orig as aliased;
    "#;
    let src_c = r#"
        crate_b::aliased!();
    "#;
    let mut bytes = Vec::new();
    let mut fs = vec![0u32];
    for s in [src_a, src_b, src_c] {
        bytes.extend_from_slice(s.as_bytes());
        fs.push(bytes.len() as u32);
    }
    let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
    let toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
    let mut syn = Syn::new(1).unwrap();
    let starts: Vec<u32> = out.file_token_start[..3].to_vec();
    let parsed = syn.parse(&toks, 0, toks.len(), &starts).unwrap();
    assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
    let arena = parsed.arena.into_arena();
    let roots: Vec<u32> = (0..arena.len())
        .filter(|&i| arena.kind(i) == k::FILE && arena.parent[i] == concorde_expand::arena::NONE)
        .map(|i| i as u32)
        .collect();
    assert_eq!(roots.len(), 3);
    let mut ex = Expander::new(ExpandInput {
        toks,
        src: Source::new(bytes),
        syms,
        arena,
        crates: vec![
            CrateInfo { name: "crate_a".into(), edition: 2024, root: roots[0], cfg: Default::default(), env: vec![], deps: vec![] },
            CrateInfo { name: "crate_b".into(), edition: 2024, root: roots[1], cfg: Default::default(), env: vec![], deps: vec![("crate_a".into(), 0)] },
            CrateInfo { name: "crate_c".into(), edition: 2024, root: roots[2], cfg: Default::default(), env: vec![], deps: vec![("crate_b".into(), 1)] },
        ],
    });
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(ex.expansions.len(), 1, "expected crate_b::aliased!() to expand");
    // Locate the emitted `$crate` token and confirm its hygiene resolves to crate 0 (`crate_a`), not `crate_b` or `crate_c`.
    let dc_tok = (0..ex.toks.len())
        .find(|&i| ex.toks.kind[i] == concorde_expand::tok::kind::IDENT && ex.toks.aux[i] == concorde_expand::tok::DOLLAR_CRATE)
        .expect("expected emitted DOLLAR_CRATE token");
    let m = ex.hyg.dollar_crate_macro(ex.toks.ctx[dc_tok]).expect("dollar_crate_macro");
    assert_eq!(ex.macros[m as usize].crate_id, 0, "$crate in re-exported macro must resolve to defining crate_a (0)");
}

#[test]
fn cfg_attr_emitting_cfg_strips_all_syntactic_positions() {
    let code = r#"
        // 01-minimal shape: duplicate fn gated by `#[cfg_attr(all(), cfg(any()))]`
        pub fn dup_fn() -> u32 { 1 }
        #[cfg_attr(all(), cfg(any()))]
        pub fn dup_fn() -> u32 { 2 }

        // 03-module-macro-shape / portable-atomic shape
        #[macro_use]
        mod atomic_64_macros {
            #[macro_export]
            macro_rules! atomic_64 { () => { pub const ATOMIC_OK: u32 = 1; }; }
        }
        #[cfg_attr(all(), cfg(any()))]
        #[macro_use]
        mod atomic_64_macros {
            #[macro_export]
            macro_rules! atomic_64 { () => { pub const ATOMIC_DEAD: u32 = 2; }; }
        }
        atomic_64!();

        // Multi-attr, nested cfg_attr, outer-false cfg_attr, inner `#![cfg_attr(..., cfg(...))]`, out-of-line mod
        #[cfg_attr(all(), allow(dead_code), cfg(any()), inline)]
        pub fn multi_killed() {}
        #[cfg_attr(all(), allow(dead_code), cfg(all()), inline)]
        pub fn multi_kept() {}
        #[cfg_attr(all(), cfg_attr(all(), cfg(any())))]
        pub fn nested_killed() {}
        #[cfg_attr(any(), cfg_attr(all(), cfg(any())))]
        pub fn nested_outer_false_kept() {}
        mod inner_killed {
            #![cfg_attr(all(), cfg(any()))]
            pub fn inside_inner_killed() {}
        }
        #[cfg_attr(all(), cfg(any()))]
        mod nonexistent_out_of_line;

        // Struct fields & enum variants
        pub struct S {
            pub live_f: u32,
            #[cfg_attr(all(), cfg(any()))]
            pub dead_f: u32,
        }
        pub enum E {
            LiveV,
            #[cfg_attr(all(), cfg(any()))]
            DeadV,
        }

        // Macro-expanded item gated by `#[cfg_attr(all(), cfg(any()))]`
        macro_rules! emit_gated {
            () => {
                #[cfg_attr(all(), cfg(any()))]
                pub fn macro_killed() {}
                pub fn macro_kept() {}
            };
        }
        emit_gated!();

        // Params, statements, exprs, match arms inside a body
        pub fn body_cfg(
            live_p: u32,
            #[cfg_attr(all(), cfg(any()))] dead_p: u32,
        ) -> u32 {
            #[cfg_attr(all(), cfg(any()))]
            let dead_stmt = 99u32;
            let live_stmt = [1u32, #[cfg_attr(all(), cfg(any()))] 2u32];
            match live_p {
                0 => live_stmt[0],
                #[cfg_attr(all(), cfg(any()))]
                1 => 111u32,
                _ => 222u32,
            }
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(code, 2024, false);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);

    let live_names = |kind: u16| -> Vec<String> {
        (0..ex.arena.len())
            .filter(|&i| ex.arena.kind(i) == kind && !ex.is_dead(i))
            .map(|i| String::from_utf8_lossy(ex.syms.text(&ex.src, ex.arena.payload[i])).into_owned())
            .collect()
    };
    let fns = live_names(k::FN);
    assert_eq!(fns.iter().filter(|n| n.as_str() == "dup_fn").count(), 1, "expected 1 live dup_fn, got {fns:?}");
    assert!(fns.contains(&"multi_kept".to_string()));
    assert!(fns.contains(&"nested_outer_false_kept".to_string()));
    assert!(fns.contains(&"macro_kept".to_string()));
    assert!(fns.contains(&"body_cfg".to_string()));
    for dead in ["multi_killed", "nested_killed", "inside_inner_killed", "macro_killed"] {
        assert!(!fns.contains(&dead.to_string()), "expected `{dead}` to be stripped, got {fns:?}");
    }
    let mods = live_names(k::MOD);
    assert_eq!(mods, vec!["atomic_64_macros"], "expected only 1 live atomic_64_macros mod, got {mods:?}");
    let consts = live_names(k::CONST);
    assert_eq!(consts, vec!["ATOMIC_OK"], "expected ATOMIC_OK from live macro, got {consts:?}");
    let fields = live_names(concorde_syntax::ast::FIELD);
    assert_eq!(fields, vec!["live_f"], "expected dead_f stripped, got {fields:?}");
    let variants = live_names(concorde_syntax::ast::VARIANT);
    assert_eq!(variants, vec!["LiveV"], "expected DeadV stripped, got {variants:?}");
    let pat_idents = live_names(concorde_syntax::ast::PAT_IDENT);
    assert!(pat_idents.contains(&"live_p".to_string()) && pat_idents.contains(&"live_stmt".to_string()));
    assert!(!pat_idents.contains(&"dead_p".to_string()), "expected dead_p stripped, got {pat_idents:?}");
    assert!(!pat_idents.contains(&"dead_stmt".to_string()), "expected dead_stmt stripped, got {pat_idents:?}");
    let live_arms = (0..ex.arena.len()).filter(|&i| ex.arena.kind(i) == concorde_syntax::ast::ARM && !ex.is_dead(i)).count();
    assert_eq!(live_arms, 2, "expected 2 live match arms (arm `1 => 111` stripped)");
}

#[test]
fn test_harness_fn_location_handles_macro_and_synth_ext_spans() {
    let code = r#"
        macro_rules! mk_test {
            ($name:ident) => {
                #[test]
                fn $name() {}
            };
        }
        mk_test!(macro_gen_test);
    "#;
    let mut bytes = code.as_bytes().to_vec();
    let test_start = bytes.len() as u32;
    bytes.extend_from_slice(b"pub fn stub() {}");
    let fs = [0u32, test_start, bytes.len() as u32];
    let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
    let toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
    let mut syn = Syn::new(1).unwrap();
    let starts = vec![out.file_token_start[0], out.file_token_start[1]];
    let parsed = syn.parse(&toks, 0, toks.len(), &starts).unwrap();
    assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
    let arena = parsed.arena.into_arena();
    let roots: Vec<u32> = (0..arena.len())
        .filter(|&i| arena.kind(i) == k::FILE && arena.parent[i] == concorde_expand::arena::NONE)
        .map(|i| i as u32)
        .collect();
    assert_eq!(roots.len(), 2);
    let mut ex = Expander::new(ExpandInput {
        toks,
        src: Source::new(bytes),
        syms,
        arena,
        crates: vec![
            CrateInfo {
                name: "my_crate".into(),
                edition: 2024,
                root: roots[0],
                cfg: concorde_expand::cfg::CfgSet::from_lines(["test"]),
                env: vec![],
                deps: vec![("test".into(), 1)],
            },
            CrateInfo {
                name: "test".into(),
                edition: 2024,
                root: roots[1],
                cfg: Default::default(),
                env: vec![],
                deps: vec![],
            },
        ],
    });
    ex.files = vec![
        concorde_expand::driver::FileMeta { path: std::path::PathBuf::from("src/lib.rs"), start: 0 },
        concorde_expand::driver::FileMeta { path: std::path::PathBuf::from("test/lib.rs"), start: test_start },
    ];
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    // Simulate a proc-macro-synthesized `EXT_BASE` span on the generated fn's name token (`#1692` crash repro).
    let fn_node = (0..ex.arena.len())
        .find(|&i| ex.arena.kind(i) == k::FN && !ex.is_dead(i) && ex.syms.text(&ex.src, ex.arena.payload[i]) == b"macro_gen_test")
        .expect("macro-generated test fn");
    let (ext_lo, ext_hi) = ex.src.add(b"macro_gen_test");
    assert!(ext_lo >= concorde_expand::tok::EXT_BASE);
    let mut name_tok = None;
    for t in ex.arena.tok_lo[fn_node] as usize..ex.arena.tok_hi[fn_node] as usize {
        if ex.toks.kind[t] == concorde_expand::tok::kind::IDENT
            && ex.syms.text(&ex.src, ex.toks.aux[t]) == b"macro_gen_test"
        {
            ex.toks.lo[t] = ext_lo;
            ex.toks.hi[t] = ext_hi;
            name_tok = Some(t);
            break;
        }
    }
    assert!(name_tok.is_some(), "expected macro_gen_test ident token");
    // Must not panic even when the name token has an `EXT_BASE` offset!
    ex.expand_test_harness(&mut syn, concorde_expand::driver::HarnessCfg { krate: 0, abort: false }).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
}

#[test]
fn objc2_nop_asm_in_expr_position_emits_unit_block() {
    let src = r#"
        #[rustc_builtin_macro]
        macro_rules! asm { () => {} }

        pub fn retain_autoreleased(x: usize) {
            unsafe { asm!("nop", options(nomem, preserves_flags, nostack)) };
            let (): () = unsafe { asm!("nop") };
            unsafe { asm!("nop", in(reg) x, options(nomem, preserves_flags, nostack)) };
        }
    "#;
    for is_x64 in [false, true] {
        let (mut ex, mut syn) = expand_snippet(src, 2021, false);
        if is_x64 {
            ex.opts.target_x86_64 = true;
            ex.crates[0].cfg = concorde_expand::cfg::CfgSet::from_lines(["target_arch=x86_64"]);
        } else {
            ex.crates[0].cfg = concorde_expand::cfg::CfgSet::from_lines(["target_arch=aarch64"]);
        }
        let leaves: Vec<u32> = (0..ex.arena.len())
            .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
            .map(|i| i as u32)
            .collect();
        assert!(!leaves.is_empty());
        ex.expand_bodies(&mut syn, &leaves).unwrap();
        assert!(ex.syntax_errors.is_empty(), "is_x64={is_x64} syntax errors: {:?}", ex.syntax_errors);
        assert!(ex.diags.is_empty(), "is_x64={is_x64} diags: {:?}", ex.diags);
        assert!(ex.inline_asms.is_empty(), "nop-only asm! should not emit InlineAsm records");
    }
}

#[test]
fn derive_clone_adds_projection_bound_for_direct_field_type() {
    let code = r#"
pub trait T {
    type A;
}

pub mod foo {
    pub trait G {
        type A;
    }
}

#[derive(Clone, Debug)]
pub struct Direct<G: T> {
    iter: G::A,
}

#[derive(Clone)]
pub struct Tuple<G: T>(G::A);

#[derive(Clone)]
pub struct Qualified<G: T> {
    _other: foo::G::A,
    _g: G,
}
"#;
    let (ex, _syn) = expand_snippet(code, 2021, false);
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let mut expanded = String::new();
    for e in &ex.expansions {
        let (lo, hi) = if e.lo < e.hi {
            (e.lo as usize, e.hi as usize)
        } else if e.root != concorde_expand::arena::NONE {
            let r = e.root as usize;
            (ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize)
        } else {
            continue;
        };
        expanded.push_str(&tokens_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi));
        expanded.push('\n');
    }
    assert!(
        expanded.contains("for Direct < G > where G::A : $crate::clone::Clone"),
        "expected G::A: Clone where-bound for Direct:\n{expanded}"
    );
    assert!(
        expanded.contains("for Direct < G > where G::A : $crate::fmt::Debug"),
        "expected G::A: Debug where-bound for Direct:\n{expanded}"
    );
    assert!(
        expanded.contains("for Tuple < G > where G::A : $crate::clone::Clone"),
        "expected G::A: Clone where-bound for Tuple:\n{expanded}"
    );
    // `foo::G::A` must NOT trigger a `G::A: Clone` bound on `Qualified`.
    let qual_idx = expanded.find("for Qualified").expect("Qualified Clone impl");
    assert!(
        !expanded[qual_idx..].contains("G::A"),
        "qualified path `foo::G::A` should not emit `G::A` projection bound:\n{}",
        &expanded[qual_idx..]
    );
}

#[test]
fn turbofish_paren_trait_bounds_parse_like_anyhow_ensure() {
    let code = r#"
pub struct G<T: ?Sized>(*const T);
pub type X = G<dyn Fn::() + Sync>;
pub type Y = G<dyn FnMut::(usize, u8) -> bool + Send>;
pub fn call<F: FnOnce::() -> usize>(f: F) -> usize { f() }
"#;
    let (ex, _syn) = expand_snippet(code, 2021, false);
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
}

#[test]
fn fn_param_pat_macro_expands_in_header_like_rayon_multizip() {
    let code = r#"
macro_rules! nest {
    ($a:ident, $b:ident) => { ($a, $b) };
    ($a:ident, $($rest:ident),+) => { ($a, nest!($($rest),+)) };
}

pub fn flatten<A, B, C>(nest!(A, B, C): nest!(A, B, C)) -> (A, B, C) {
    (A, B, C)
}
"#;
    let (mut ex, mut syn) = expand_snippet(code, 2021, false);
    ex.expand_header_types(&mut syn, 32).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    // Both `PAT_MACRO` and `TY_MACRO` nested calls (outer + inner = 4 calls) must have expanded.
    let pat_macros: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::PAT_MACRO && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(pat_macros.len(), 2, "expected outer + inner PAT_MACRO nodes");
    for pm in pat_macros {
        assert!(ex.exp_of.contains_key(&pm), "PAT_MACRO {pm} was not expanded in header");
    }
}

#[test]
fn renamed_and_macro_emitted_proc_macro_attrs_expand_like_enumflags2_and_tokio() {
    use concorde_expand::procmacro::{ATTR, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text};
    use std::sync::{Arc, Mutex};

    let derive_decls = vec![
        PmDecl { name: "bitflags_internal".into(), kind: ATTR, index: 0, attrs: vec![] },
        PmDecl { name: "test_rt".into(), kind: ATTR, index: 1, attrs: vec![] },
    ];
    let derive_stub = stub_text(&derive_decls);

    // Crate 1 (`reexp`): direct `as`-renamed re-export (enumflags2) + macro-emitted `as`-renamed re-export (tokio).
    let reexp_src = r#"
pub use pm_impl::bitflags_internal as bitflags;

macro_rules! cfg_macros {
    ($($item:item)*) => { $($item)* };
}
macro_rules! cfg_rt {
    ($($item:item)*) => { $($item)* };
}
cfg_macros! {
    cfg_rt! {
        pub use pm_impl::test_rt as test;
    }
}
"#;

    // Crate 2 (`app`): uses bare imported `#[bitflags]`, qualified `#[reexp::bitflags]`, and `#[reexp::test]`.
    let app_src = r#"
use reexp::bitflags;

#[bitflags]
pub enum E1 { A = 1 }

#[reexp::bitflags]
pub enum E2 { B = 2 }

#[reexp::test]
fn my_async_test() {}
"#;

    let (mut ex, mut syn) = multi_crate_pm(
        &[&derive_stub, reexp_src, app_src],
        &[
            ("pm_impl", 2021, 0, &[]),
            ("reexp", 2021, 1, &[("pm_impl", 0)]),
            ("app", 2021, 2, &[("reexp", 1)]),
        ],
    );

    let hits = Arc::new(Mutex::new(Vec::<u32>::new()));
    struct Host(Arc<Mutex<Vec<u32>>>);
    impl PmHost for Host {
        fn expand(
            &mut self,
            index: u32,
            globals: [PmSpan; 3],
            _attr: Option<&[PmTok]>,
            input: &[PmTok],
            cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            self.0.lock().unwrap().push(index);
            let mut out = input.to_vec();
            if index == 0 {
                out.extend(cx.lex("pub const FROM_BITFLAGS: u32 = 1;", globals[1])?);
            } else {
                out.extend(cx.lex("pub const FROM_TOKIO_TEST: u32 = 2;", globals[1])?);
            }
            Ok(PmOut { tokens: Ok(out), diags: vec![] })
        }
    }

    let mut pm_crates = concorde_cpu::FxMap::default();
    pm_crates.insert(0u16, derive_decls);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(Host(hits.clone())))), pm_crates);

    ex.start();
    ex.run(&mut syn, 32).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let mut got = hits.lock().unwrap().clone();
    got.sort_unstable();
    assert_eq!(got, vec![0, 0, 1], "expected 2 bitflags_internal + 1 test_rt invocations, got {got:?}");
}

#[test]
fn forwarded_path_and_ty_fragments_stay_single_tt_like_bitvec() {
    let code = r#"
pub mod order {
    pub struct Lsb0;
}

macro_rules! __make_elem {
    ($typ:ident as $sto:ty, $ord:tt; $val:expr) => {
        pub fn $typ() -> ($sto, $ord) {
            ($val, $ord)
        }
    };
}

macro_rules! bitarr {
    (for $len:expr, in $sto:ty, $ord:path; $val:expr) => {
        __make_elem!(build as $sto, $ord; $val);
    };
}

bitarr!(for 10, in u8, crate::order::Lsb0; 0u8);
"#;
    let (ex, _syn) = expand_snippet(code, 2021, false);
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let mut expanded = String::new();
    for e in &ex.expansions {
        let (lo, hi) = if e.lo < e.hi {
            (e.lo as usize, e.hi as usize)
        } else if e.root != concorde_expand::arena::NONE {
            let r = e.root as usize;
            (ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize)
        } else {
            continue;
        };
        expanded.push_str(&tokens_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi));
        expanded.push('\n');
    }
    assert!(
        expanded.contains("pub fn build() -> (u8, crate::order::Lsb0)"),
        "expected forwarded `$ord:path` to match `$ord:tt` as one token tree:\n{expanded}"
    );
}

#[test]
fn renamed_crate_use_alias_in_super_glob_resolves_macro_like_crossbeam_channel() {
    let dep_src = r#"
#[macro_export]
macro_rules! crossbeam_channel_internal {
    ($v:expr) => { $v + 1 };
}
"#;
    let app_src = r#"
use crossbeam_channel as cc;

macro_rules! select_wrapper {
    ($v:expr) => { cc::crossbeam_channel_internal!($v) };
}

mod channel_tests {
    use super::*;
    pub fn run() -> u32 {
        select_wrapper!(41)
    }
}
"#;
    let (mut ex, mut syn) = multi_crate_pm(
        &[dep_src, app_src],
        &[("crossbeam_channel", 2021, 0, &[]), ("mpsc", 2021, 1, &[("crossbeam_channel", 0)])],
    );
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 1);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let mut expanded = String::new();
    for e in &ex.expansions {
        let (lo, hi) = if e.lo < e.hi {
            (e.lo as usize, e.hi as usize)
        } else if e.root != concorde_expand::arena::NONE {
            let r = e.root as usize;
            (ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize)
        } else {
            continue;
        };
        expanded.push_str(&tokens_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi));
        expanded.push('\n');
    }
    assert!(
        expanded.contains("41 + 1") && !expanded.contains("crossbeam_channel_internal"),
        "expected select_wrapper! -> cc::crossbeam_channel_internal! -> `41 + 1`, got:\n{expanded}"
    );
}

#[test]
fn x86_64_div_wide_asm_lowers_to_exact_division_like_num_bigint() {
    let src = r#"
        #[rustc_builtin_macro]
        macro_rules! asm { () => {} }

        pub fn div_wide_32(hi: u32, lo: u32, divisor: u32) -> (u32, u32) {
            let (div, rem);
            unsafe {
                asm!(
                    "div {0:e}",
                    in(reg) divisor,
                    inout("dx") hi => rem,
                    inout("ax") lo => div,
                    options(pure, nomem, nostack),
                );
            }
            (div, rem)
        }

        pub fn div_wide_64(mut hi: u64, mut lo: u64, divisor: u64) -> (u64, u64) {
            unsafe {
                asm!(
                    "div {0:r}",
                    in(reg) divisor,
                    inout("dx") hi,
                    inout("ax") lo,
                    options(pure, nomem, nostack),
                );
            }
            (lo, hi)
        }
        pub fn div_wide_macro(hi: u64, lo: u64, divisor: u64) -> (u64, u64) {
            macro_rules! cfg_digit {
                ($a:item $b:item) => { $b };
            }
            let (div, rem);
            unsafe {
                cfg_digit!(
                    macro_rules! div { () => { "div {0:e}" }; }
                    macro_rules! div { () => { "div {0:r}" }; }
                );
                asm!(
                    div!(),
                    in(reg) divisor,
                    inout("dx") hi => rem,
                    inout("ax") lo => div,
                    options(pure, nomem, nostack),
                );
            }
            (div, rem)
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2021, false);
    ex.opts.target_x86_64 = true;
    ex.crates[0].cfg = concorde_expand::cfg::CfgSet::from_lines(["target_arch=x86_64"]);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 3);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let mut expanded = String::new();
    for e in &ex.expansions {
        let (lo, hi) = if e.lo < e.hi {
            (e.lo as usize, e.hi as usize)
        } else if e.root != concorde_expand::arena::NONE {
            let r = e.root as usize;
            (ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize)
        } else {
            continue;
        };
        expanded.push_str(&tokens_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi));
        expanded.push('\n');
    }
    assert!(!expanded.contains("MaybeUninit"), "div_wide must NOT emit MaybeUninit::uninit():\n{expanded}");
    assert!(expanded.contains("<< 32") && expanded.contains("as u64"), "missing 32-bit wide div:\n{expanded}");
    assert!(expanded.contains("<< 64") && expanded.contains("as u128"), "missing 64-bit wide div:\n{expanded}");
}

#[test]
fn zvariant_tuple_field_dollar_index_parses_after_trailing_dot_float() {
    let src = r#"
        pub struct DynamicTuple<T>(pub T);
        pub struct TupleSeed<'a, T, S> { pub seeds: S, pub markers: (*const T, &'a ()) }
        struct TupleVisitor<T, S> { seeds: S, marker: *const T }

        macro_rules! tuple_impls {
            ($($len:expr => ($($n:tt $name:ident)+))+) => {
                $(
                    impl<$($name),+> DynamicTuple<($($name,)+)> {
                        pub fn signature(&self) {
                            let _ = [$(self.0.$n.signature(),)+];
                        }
                    }
                    impl<'de, $($name),+> TupleSeed<'de, ($($name,)+), ($($name,)+)> {
                        pub fn deserialize(self) {
                            let _ = ($len, TupleVisitor { seeds: self.seeds, marker: self.markers.0 });
                        }
                    }
                    impl<'de, $($name),+> TupleVisitor<($($name,)+), ($($name,)+)> {
                        pub fn visit_seq(self) -> DynamicTuple<($($name,)+)> {
                            DynamicTuple(($({
                                let _ = $len;
                                self.seeds.$n
                            },)+))
                        }
                    }
                )+
            }
        }

        tuple_impls! {
            1 => (0 T0)
            2 => (0 T0 1 T1)
            3 => (0 T0 1 T1 2 T2)
            4 => (0 T0 1 T1 2 T2 3 T3)
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2021, false);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 12);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
}

#[test]
fn expr_fragment_accepts_leading_or_pat_in_for_and_let_like_anyhow_ensure() {
    let src = r#"
        macro_rules! check_expr {
            ($lhs:expr, $op:tt, $rhs:expr) => {
                let _ = ($lhs, $rhs);
            };
        }

        pub fn test_loop(opt: Option<u32>) {
            check_expr!(for | _x in [0u32] {}, ==, ());
            check_expr!(if let | Some(_) = opt {}, ==, ());
            check_expr!(while let | None = opt {}, ==, ());
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2021, false);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 1);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
}

#[test]
fn portable_atomic_aarch64_inline_asm_lse_and_llsc_blocks() {
    let src = r#"
        #[rustc_builtin_macro] macro_rules! concat { () => {}; }
        #[rustc_builtin_macro] macro_rules! asm { () => {}; }

        macro_rules! start_lse {
            () => { ".arch_extension lse" };
        }

        pub unsafe fn cas_add(dst: *mut u128, val_lo: u64, val_hi: u64) -> (u64, u64) {
            let (mut prev_lo, mut prev_hi): (u64, u64);
            asm!(
                start_lse!(),
                "ldp x6, x7, [{dst}]",
                "2:",
                    "mov {tmp_lo}, x6",
                    "mov {tmp_hi}, x7",
                    "adds x4, x6, {val_lo}",
                    "adc x5, x7, {val_hi}",
                    concat!("casp", "a", "l", " x6, x7, x4, x5, [{dst}]"),
                    "cmp {tmp_hi}, x7",
                    "ccmp {tmp_lo}, x6, #0, eq",
                    "b.ne 2b",
                dst = in(reg) dst,
                val_lo = in(reg) val_lo,
                val_hi = in(reg) val_hi,
                tmp_lo = out(reg) _,
                tmp_hi = out(reg) _,
                out("x6") prev_lo,
                out("x7") prev_hi,
                out("x4") _,
                out("x5") _,
                options(nostack),
            );
            (prev_lo, prev_hi)
        }

        pub unsafe fn llsc_cmpxchg(
            dst: *mut u128,
            old_lo: u64,
            old_hi: u64,
            new_lo: u64,
            new_hi: u64,
        ) -> (u64, u64) {
            let (mut prev_lo, mut prev_hi): (u64, u64);
            asm!(
                "2:",
                    "ldaxp {prev_lo}, {prev_hi}, [{dst}]",
                    "cmp {prev_lo}, {old_lo}",
                    "ccmp {prev_hi}, {old_hi}, #0, eq",
                    "csel {tmp_lo}, {new_lo}, {prev_lo}, eq",
                    "csel {tmp_hi}, {new_hi}, {prev_hi}, eq",
                    "stlxp {r:w}, {tmp_lo}, {tmp_hi}, [{dst}]",
                    "cbnz {r:w}, 2b",
                dst = in(reg) dst,
                old_lo = in(reg) old_lo,
                old_hi = in(reg) old_hi,
                new_lo = in(reg) new_lo,
                new_hi = in(reg) new_hi,
                prev_lo = out(reg) prev_lo,
                prev_hi = out(reg) prev_hi,
                r = out(reg) _,
                tmp_lo = out(reg) _,
                tmp_hi = out(reg) _,
                options(nostack),
            );
            (prev_lo, prev_hi)
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2021, false);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 2);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(ex.inline_asms.len(), 2);
    // `.arch_extension lse` emits 0 words: 9 instructions total in `cas_add`, `b.ne 2b` jumps back 7 insns (-7).
    assert_eq!(ex.inline_asms[0].insns.len(), 9);
    assert_eq!(ex.inline_asms[0].insns[8], 0x5400_0001 | (((-7i32 as u32) & 0x7_FFFF) << 5));
    // 7 instructions in `llsc_cmpxchg`, `cbnz` jumps back 6 insns (-6).
    assert_eq!(ex.inline_asms[1].insns.len(), 7);
}

#[test]
fn combine_derive_with_dollar_crate_in_where_clause_parses() {
    let src = r#"
        #[rustc_builtin_macro] macro_rules! Clone { () => {}; }
        #[rustc_builtin_macro] macro_rules! Copy { () => {}; }

        pub mod stream {
            pub trait StreamOnce { type Token; type Range; type Position; type Error; }
            pub trait Stream: StreamOnce {}
        }
        pub mod error {
            pub trait ParseError<T, R, P> {}
        }

        macro_rules! combine_parser_impl {
            ($(#[$derive:meta])* pub struct $name:ident; [$($tp:tt)*] ($input:ty)) => {
                $(#[$derive])*
                pub struct $name<$($tp)*>
                where
                    <$input as $crate::stream::StreamOnce>::Error:
                        $crate::error::ParseError<
                            <$input as $crate::stream::StreamOnce>::Token,
                            <$input as $crate::stream::StreamOnce>::Range,
                            <$input as $crate::stream::StreamOnce>::Position,
                        >,
                    $input: $crate::stream::Stream,
                {
                    pub x: u8,
                }
            };
        }

        combine_parser_impl! {
            #[derive(Copy, Clone)]
            pub struct Digit;
            [Input]
            (Input)
        }
    "#;
    let (ex, _syn) = expand_snippet(src, 2021, false);
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let derived: String = ex
        .expansions
        .iter()
        .filter(|e| e.macro_id == concorde_expand::arena::NONE)
        .map(|e| tokens_to_string(&ex.toks, &ex.src, &ex.syms, e.lo as usize, e.hi as usize))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(derived.contains("crate::stream::StreamOnce"), "expected resolved crate path in derive:\n{derived}");
    assert!(!derived.contains("as $crate"), "raw $crate leaked into derive:\n{derived}");
}

#[test]
fn crc_derive_clone_preserves_gat_args_on_associated_type_projection() {
    let src = r#"
        #[rustc_builtin_macro] macro_rules! Clone { () => {}; }

        pub trait Implementation {
            type Data<W>;
        }

        #[derive(Clone)]
        pub struct Crc<W, I: Implementation> {
            data: I::Data<W>,
        }
    "#;
    let (ex, _syn) = expand_snippet(src, 2021, false);
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let derived: String = ex
        .expansions
        .iter()
        .filter(|e| e.macro_id == concorde_expand::arena::NONE)
        .map(|e| tokens_to_string(&ex.toks, &ex.src, &ex.syms, e.lo as usize, e.hi as usize))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(derived.contains("I::Data < W >:"), "expected GAT bound `I::Data < W >:` in derive:\n{derived}");
    assert!(!derived.contains("I::Data :"), "truncated non-GAT bound leaked:\n{derived}");
}

#[test]
fn ring_link_name_eagerly_expands_nested_user_macros_in_attr() {
    let src = r#"
        #[rustc_builtin_macro] macro_rules! concat { () => {}; }
        #[rustc_builtin_macro] macro_rules! stringify { () => {}; }
        #[rustc_builtin_macro] macro_rules! env { () => {}; }

        macro_rules! core_name_and_version {
            () => {
                concat!(
                    env!("CARGO_PKG_NAME"),
                    "_core_",
                    env!("CARGO_PKG_VERSION_MAJOR"),
                    "_",
                    env!("CARGO_PKG_VERSION_MINOR"),
                    "_",
                    env!("CARGO_PKG_VERSION_PATCH"),
                    "_",
                    env!("CARGO_PKG_VERSION_PRE"),
                )
            };
        }

        macro_rules! prefix {
            () => { concat!(core_name_and_version!(), "_") };
        }

        macro_rules! prefixed_item {
            { $attr:ident $name:ident { $item:item } } => {
                #[$attr = concat!(prefix!(), stringify!($name))]
                $item
            };
        }

        extern "C" {
            prefixed_item! {
                link_name
                CRYPTO_memcmp
                {
                    fn CRYPTO_memcmp(a: *const u8, b: *const u8, len: usize) -> i32;
                }
            }
        }

        #[unsafe(export_name = concat!(prefix!(), "exported"))]
        pub fn exported() {}

        #[cfg_attr(all(), link_name = concat!(prefix!(), "cfg_sym"))]
        extern "C" {
            fn cfg_sym();
        }

        pub fn body_extern() {
            extern "C" {
                prefixed_item! {
                    link_name
                    bssl_constant_time_test_main
                    {
                        fn bssl_constant_time_test_main() -> i32;
                    }
                }
            }
            let _ = bssl_constant_time_test_main;
        }
    "#;
    let bytes = src.as_bytes();
    let lex = CpuLexer::new(1).lex_blocking(bytes, &[0, bytes.len() as u32]).unwrap();
    let mut toks = Toks {
        kind: lex.kind().to_vec(),
        flags: lex.flags().to_vec(),
        lo: lex.lo().to_vec().into(),
        hi: lex.hi().to_vec().into(),
        aux: lex.aux().to_vec(),
        ctx: vec![0; lex.kind().len()],
    };
    let src_buf = Source::new(bytes.to_vec());
    let syms = Symbols::new(lex.sym_lo().to_vec(), lex.sym_hi().to_vec());
    let mut syn = Syn::new(1).unwrap();
    let parsed = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
    assert!(parsed.errors.is_empty());
    toks.ctx.resize(toks.len(), 0);
    let mut ex = Expander::new(ExpandInput {
        toks,
        src: src_buf,
        syms,
        arena: parsed.arena.into_arena(),
        crates: vec![CrateInfo {
            name: "ring".into(),
            edition: 2021,
            root: 0,
            cfg: concorde_expand::cfg::CfgSet::default(),
            env: vec![
                ("CARGO_PKG_NAME".into(), "ring".into()),
                ("CARGO_PKG_VERSION_MAJOR".into(), "0".into()),
                ("CARGO_PKG_VERSION_MINOR".into(), "17".into()),
                ("CARGO_PKG_VERSION_PATCH".into(), "14".into()),
                ("CARGO_PKG_VERSION_PRE".into(), String::new()),
            ],
            deps: vec![],
        }],
    });
    ex.start();
    ex.run(&mut syn, 64).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let attrs: Vec<String> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::ATTR && !ex.is_dead(i))
        .map(|i| tokens_to_string(&ex.toks, &ex.src, &ex.syms, ex.arena.tok_lo[i] as usize, ex.arena.tok_hi[i] as usize))
        .collect();
    let joined = attrs.join("\n");
    assert!(joined.contains(r#"#[link_name = "ring_core_0_17_14__CRYPTO_memcmp"]"#), "attrs:\n{joined}");
    assert!(joined.contains(r#"#[unsafe(export_name = "ring_core_0_17_14__exported")]"#), "attrs:\n{joined}");
    assert!(joined.contains(r#"#[cfg_attr(all(), link_name = "ring_core_0_17_14__cfg_sym")]"#), "attrs:\n{joined}");
    assert!(joined.contains(r#"#[link_name = "ring_core_0_17_14__bssl_constant_time_test_main"]"#), "attrs:\n{joined}");
}

#[test]
fn wast_derive_on_raw_keyword_struct_names_emits_raw_idents() {
    let src = r#"
        #[rustc_builtin_macro] macro_rules! Debug { () => {}; }
        #[rustc_builtin_macro] macro_rules! Copy { () => {}; }
        #[rustc_builtin_macro] macro_rules! Clone { () => {}; }

        macro_rules! custom_keyword {
            ($name:ident = $kw:expr) => {
                #[derive(Debug, Copy, Clone)]
                pub struct $name(pub u32);
            };
        }

        custom_keyword!(r#do = "do");
        custom_keyword!(r#extern = "extern");
        custom_keyword!(r#else = "else");
        custom_keyword!(r#if = "if");
        custom_keyword!(r#loop = "loop");
        custom_keyword!(r#mut = "mut");
        custom_keyword!(r#type = "type");
        custom_keyword!(r#ref = "ref");
        custom_keyword!(r#final = "final");
        custom_keyword!(r#try = "try");
        custom_keyword!(r#struct = "struct");
        custom_keyword!(r#async = "async");
    "#;
    let (ex, _syn) = expand_snippet(src, 2021, false);
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let derived: String = ex
        .expansions
        .iter()
        .filter(|e| e.macro_id == concorde_expand::arena::NONE)
        .map(|e| tokens_to_string(&ex.toks, &ex.src, &ex.syms, e.lo as usize, e.hi as usize))
        .collect::<Vec<_>>()
        .join("\n");
    for kw in ["do", "extern", "else", "if", "loop", "mut", "type", "ref", "final", "try", "struct", "async"] {
        assert!(derived.contains(&format!("for r#{kw}")), "missing `for r#{kw}` in derive:\n{derived}");
        assert!(derived.contains(&format!("\"{kw}\"")), "Debug must print unprefixed `\"{kw}\"`: \n{derived}");
    }
}

#[test]
fn crypto_bigint_header_const_arg_and_array_len_expand_macros() {
    let src = r#"
        pub struct Limb;
        impl Limb { pub const BITS: usize = 64; }
        pub struct Uint<const LIMBS: usize>([u64; LIMBS]);

        macro_rules! nlimbs {
            ($bits:expr) => {
                $bits / $crate::Limb::BITS
            };
        }

        macro_rules! impl_uint_aliases {
            ($(($name:ident, $bits:expr)),+) => {
                $(
                    pub type $name = Uint<{ nlimbs!($bits) }>;
                )+
            };
        }

        impl_uint_aliases!((U256, 256), (U384, 384));

        pub type DoubleArr = [u8; nlimbs!(256) * 2];
        pub type MaskArr = [u8; (!0usize) & 7];
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2021, false);
    ex.expand_header_types(&mut syn, 64).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let consts: Vec<String> = (0..ex.arena.len())
        .filter(|&i| matches!(ex.arena.kind(i), 92 | 94) && !ex.is_dead(i))
        .map(|i| tokens_to_string(&ex.toks, &ex.src, &ex.syms, ex.arena.tok_lo[i] as usize, ex.arena.tok_hi[i] as usize))
        .collect();
    let joined = consts.join("\n");
    assert!(joined.contains("256 / crate::Limb::BITS"), "U256 const arg not expanded:\n{joined}");
    assert!(joined.contains("384 / crate::Limb::BITS"), "U384 const arg not expanded:\n{joined}");
    assert!(joined.contains("(256 / crate::Limb::BITS) * 2"), "precedence parens missing in array len:\n{joined}");
    assert!(joined.contains("(! 0usize) & 7") || joined.contains("(!0usize) & 7"), "unary ! corrupted:\n{joined}");
    assert!(!joined.contains("nlimbs!"), "unexpanded nlimbs! remained:\n{joined}");
    assert!(!joined.contains("$crate"), "raw $crate leaked into const arg:\n{joined}");
}

#[test]
fn x86_64_libm_sse_sqrt_and_fma_asm_lower_to_real_math() {
    let src = r#"
        #[rustc_builtin_macro] macro_rules! asm { () => {}; }

        pub fn sqrtf(mut x: f32) -> f32 {
            unsafe { asm!("sqrtss {x}, {x}", x = inout(xmm_reg) x, options(nostack, nomem, pure)) };
            x
        }
        pub fn sqrt(mut x: f64) -> f64 {
            unsafe { asm!("sqrtsd {x}, {x}", x = inout(xmm_reg) x, options(nostack, nomem, pure)) };
            x
        }
        pub unsafe fn fma_fma3(mut x: f64, y: f64, z: f64) -> f64 {
            asm!("vfmadd213sd {x}, {y}, {z}", x = inout(xmm_reg) x, y = in(xmm_reg) y, z = in(xmm_reg) z, options(nostack, nomem, pure));
            x
        }
        pub unsafe fn fma_fma4(mut x: f32, y: f32, z: f32) -> f32 {
            asm!("vfmaddss {x}, {x}, {y}, {z}", x = inout(xmm_reg) x, y = in(xmm_reg) y, z = in(xmm_reg) z, options(nostack, nomem, pure));
            x
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2021, false);
    ex.opts.target_x86_64 = true;
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 4);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert!(ex.inline_asms.is_empty());
    let mut expanded = String::new();
    for e in &ex.expansions {
        let (lo, hi) = if e.lo < e.hi {
            (e.lo as usize, e.hi as usize)
        } else if e.root != concorde_expand::arena::NONE {
            let r = e.root as usize;
            (ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize)
        } else {
            continue;
        };
        expanded.push_str(&tokens_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi));
        expanded.push('\n');
    }
    assert!(!expanded.contains("MaybeUninit"), "x86 SSE math must not emit MaybeUninit:\n{expanded}");
    assert!(expanded.contains("_mm_sqrt_ss") && expanded.contains("_mm_cvtss_f32"), "missing sqrtss:\n{expanded}");
    assert!(expanded.contains("_mm_sqrt_sd") && expanded.contains("_mm_cvtsd_f64"), "missing sqrtsd:\n{expanded}");
    assert!(expanded.contains("__concorde_fma_a * __concorde_fma_b + __concorde_fma_c"), "missing fma:\n{expanded}");
}

#[test]
fn encode_unicode_expr_fragment_cast_followed_by_le_and_chained_as() {
    let src = r#"
        macro_rules! check_pair {
            ($a:expr, $b:expr) => {
                let _ = ($a, $b);
            };
        }

        pub fn oks(u8c: u8, other: u32, c: char) {
            check_pair!(u8c == other as u8, other as u8 <= 127 && c == other as u8 as char);
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2021, false);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 1);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
}

#[test]
fn zbus_path_fragment_with_type_generics_parses_as_expr_path_not_binary_lt() {
    let src = r#"
        #[rustc_builtin_macro] macro_rules! stringify { () => {}; }

        pub struct S<T>(core::marker::PhantomData<T>);
        impl<T> S<T> { pub fn f() -> u32 { 42 } }
        pub struct Punctuated<T, P>(core::marker::PhantomData<(T, P)>);
        impl<T, P> Punctuated<T, P> { pub fn parse_terminated() -> u32 { 7 } }

        macro_rules! call_path {
            ($p:path) => {{
                let _s: &'static str = stringify!($p);
                ($p)()
            }};
        }

        pub fn test_paths() -> (u32, u32) {
            (call_path!(S<u8>::f), call_path!(Punctuated<u8, Option<u16>>::parse_terminated))
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2021, false);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    // Must parse `S<u8>::f` and `Punctuated<u8, Option<u16>>::parse_terminated` as `E_PATH`, NEVER `E_BINARY` (`<`)!
    let has_e_binary = (0..ex.arena.len())
        .any(|i| ex.arena.kind(i) == concorde_syntax::ast::E_BINARY && !ex.is_dead(i));
    assert!(!has_e_binary, "generic `:path` in expr position was misparsed as E_BINARY (`<`)!");
    // `stringify!($p)` must still omit the invisible `::` turbofish tokens.
    let expanded: String = ex
        .expansions
        .iter()
        .filter_map(|e| {
            let (lo, hi) = if e.lo < e.hi {
                (e.lo as usize, e.hi as usize)
            } else if e.root != concorde_expand::arena::NONE {
                let r = e.root as usize;
                (ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize)
            } else {
                return None;
            };
            Some(tokens_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi))
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(expanded.contains("\"S<u8>::f\""), "stringify!($p) changed:\n{expanded}");
}

#[test]
fn ed2024_expr_fragment_struct_patterns_let_chains_and_block_conditions() {
    let src = r#"
        struct S { f: u32 }
        struct T { g: u32 }
        fn get_s() -> S { S { f: 10 } }
        fn get_t() -> T { T { g: 20 } }
        fn get_arr() -> [S; 2] { [S { f: 1 }, S { f: 2 }] }

        macro_rules! id_expr { ($e:expr) => { $e }; }

        pub fn check_all(c: bool) -> u32 {
            let r1 = id_expr!(if let S { f } = get_s() { f } else { 0 });
            let r2 = id_expr!(if let S { f } = get_s() && let T { g } = get_t() { f + g } else { 0 });
            let r3 = id_expr!(if const { true } { 11 } else { 0 });
            let r4 = id_expr!(if unsafe { true } { 12 } else { 0 });
            let r5 = id_expr!(if { true } { 13 } else { 0 });
            let r6 = id_expr!(match unsafe { 2u32 } { 2 => 14, _ => 0 });
            let r7 = id_expr!(match const { 3u32 } { 3 => 15, _ => 0 });
            let r8 = id_expr!(if c && unsafe { true } && let Some(v) = Some(16u32) { v } else { 0 });
            let r9 = id_expr!(if let Some(x) = if c { Some(1u32) } else { None } { x } else { 0 });
            let mut sum = 0u32;
            id_expr!(for S { f } in get_arr() { sum += f; });
            id_expr!(for i in 0.. { sum += i; if i == 2 { break; } });
            id_expr!(while let S { f } = get_s() { sum += f; break; });
            r1 + r2 + r3 + r4 + r5 + r6 + r7 + r8 + r9 + sum
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2024, false);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(ex.expansions.len(), 12, "expected all 12 id_expr! invocations to expand cleanly");
}

#[test]
fn derive_default_enum_respects_cfg_attr_default_and_nested_cfg_attr() {
    let src = r#"
        #[derive(Default)]
        pub enum Mode {
            #[cfg_attr(false, default)]
            Off,
            #[cfg_attr(true, doc = "active", default)]
            On,
            Other,
        }

        #[derive(Default)]
        pub enum Nested {
            First,
            #[cfg_attr(all(), cfg_attr(not(any()), default))]
            Second,
        }
    "#;
    let (ex, _syn) = expand_snippet(src, 2024, false);
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let expanded: String = ex
        .expansions
        .iter()
        .map(|e| tokens_to_string(&ex.toks, &ex.src, &ex.syms, e.lo as usize, e.hi as usize))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(expanded.contains("Mode::On") || expanded.contains("Mode :: On"), "Mode::default() must pick cfg_attr(true, default) variant:\n{expanded}");
    assert!(!expanded.contains("Mode::Off") && !expanded.contains("Mode :: Off"), "Mode::default() must skip cfg_attr(false, default):\n{expanded}");
    assert!(expanded.contains("Nested::Second") || expanded.contains("Nested :: Second"), "Nested::default() must handle nested cfg_attr:\n{expanded}");
}

#[test]
fn objc2_nop_asm_explicit_high_regs_x16_x17_x30() {
    let src = r#"
        #[rustc_builtin_macro] macro_rules! asm { () => {}; }

        pub fn move_to_high_regs(mut ptr: *mut u8) -> *mut u8 {
            unsafe {
                asm!("nop", inout("x16") ptr);
                asm!("nop", inout("x17") ptr);
                asm!("nop", inout("x30") ptr);
                asm!("nop", inout("lr") ptr);
            }
            ptr
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2024, false);
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert!(ex.inline_asms.is_empty(), "nop barriers on x16/x17/x30 must lower cleanly without clobbering regs");
    assert_eq!(ex.expansions.len(), 4);
}

#[test]
fn indoc_eager_proc_macro_inside_format_args_concat_and_attr_values() {
    use concorde_expand::procmacro::{BANG, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text};
    use std::sync::{Arc, Mutex};

    let pm_decls = vec![PmDecl { name: "indoc".into(), kind: BANG, index: 0, attrs: vec![] }];
    let pm_src = stub_text(&pm_decls);
    let app_src = r#"
        #[rustc_builtin_macro] macro_rules! format_args { () => {}; }
        #[rustc_builtin_macro] macro_rules! concat { () => {}; }
        macro_rules! format {
            ($($arg:tt)*) => { format_args!($($arg)*) };
        }

        use indoc_pm::indoc;

        pub const JOINED: &str = concat!(indoc! {"hello"}, " world");

        #[export_name = indoc! {"direct_sym"}]
        #[link_section = concat!(indoc! {".sec_"}, "a")]
        pub fn indoc_as_format_string(x: u32) {
            let _a = format!(indoc! {"{}"}, true);
            let _b = format_args!(concat!(indoc! {"{}"}), x);
            let _c = format_args!(indoc! {"v={}"}, 42);
        }
    "#;

    let (mut ex, mut syn) = multi_crate_pm(
        &[&pm_src, app_src],
        &[("indoc_pm", 2021, 0, &[]), ("app", 2021, 1, &[("indoc_pm", 0)])],
    );

    let calls = Arc::new(Mutex::new(0usize));
    struct IndocHost(Arc<Mutex<usize>>);
    impl PmHost for IndocHost {
        fn expand(
            &mut self,
            index: u32,
            globals: [PmSpan; 3],
            _attr: Option<&[PmTok]>,
            input: &[PmTok],
            cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            assert_eq!(index, 0);
            *self.0.lock().unwrap() += 1;
            let lit = input.first().map(|t| t.text.as_str()).unwrap_or("");
            let toks = cx.lex(&format!("\"{lit}\""), globals[1])?;
            Ok(PmOut { tokens: Ok(toks), diags: vec![] })
        }
    }

    let mut pm_crates = concorde_cpu::FxMap::default();
    pm_crates.insert(0u16, pm_decls);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(IndocHost(calls.clone())))), pm_crates);

    // While `pm_hold(true)` is active, eager builtins containing proc-macro args must not fire the host.
    ex.pm_hold(true);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    assert_eq!(*calls.lock().unwrap(), 0, "eager proc macros must stay held while pm_hold(true)");

    // Release hold and expand items + bodies.
    ex.pm_hold(false);
    ex.run(&mut syn, 16).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| {
            matches!(ex.arena.kind(i), k::FN_BODY | concorde_syntax::ast::CONST_INIT)
                && ex.arena.size[i] == 1
                && !ex.is_dead(i)
        })
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();

    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(*calls.lock().unwrap(), 6, "expected 6 indoc! invocations (2 attr values + 1 concat const + 3 format_args)");
    assert_eq!(ex.formats.len(), 3, "expected 3 expanded format_args records");
    use concorde_expand::builtins::format::Piece;
    // Round 1: `format_args!(concat!(indoc! {"{}"}), x)` and `format_args!(indoc! {"v={}"}, 42)`.
    // Round 2: `format!(indoc! {"{}"}, true)` -> `format_args!(indoc! {"{}"}, true)`.
    assert_eq!(ex.formats[0].n_args, 1);
    assert_eq!(ex.formats[1].pieces, vec![Piece::Lit("v=42".into())]);
    assert_eq!(ex.formats[1].n_args, 0);
    assert_eq!(ex.formats[2].n_args, 1);
    assert!(matches!(ex.formats[2].pieces.as_slice(), [Piece::Arg(_)]));

    let lits: Vec<String> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == concorde_syntax::ast::E_LIT && !ex.is_dead(i))
        .map(|i| {
            let t = ex.arena.tok_lo[i] as usize;
            String::from_utf8_lossy(ex.src.text(ex.toks.lo[t], ex.toks.hi[t])).into_owned()
        })
        .collect();
    assert!(lits.contains(&"\"hello world\"".to_string()), "concat!(indoc!(\"hello\"), \" world\") must fold; lits={lits:?}");

    let attr_texts: Vec<String> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::ATTR && !ex.is_dead(i))
        .map(|i| tokens_to_string(&ex.toks, &ex.src, &ex.syms, ex.arena.tok_lo[i] as usize, ex.arena.tok_hi[i] as usize))
        .collect();
    assert!(attr_texts.iter().any(|s| s.contains("\"direct_sym\"")), "export_name attr must expand indoc!; attrs={attr_texts:?}");
    assert!(attr_texts.iter().any(|s| s.contains("\".sec_a\"")), "link_section attr must expand concat!(indoc!(...)); attrs={attr_texts:?}");
}

#[test]
fn zerocopy_impl_inside_const_block_expands_const_arg_macro() {
    let src = r#"
        #[macro_export]
        macro_rules! ident_id {
            ($field:ident) => { 999u128 };
            ($field:literal) => { $field };
        }
        pub const STRUCT_VARIANT_ID: u128 = 0;
        pub trait HasField<const V: u128, const F: u128> { type Type; }

        mod tuples {
            macro_rules! impl_tuple {
                ($($T:ident $I:tt),+ $(,)?) => {
                    impl_tuple!(@all [] [$($T $I)+]);
                };
                (@all [$($head_T:ident $head_I:tt)*] [$next_T:ident $next_I:tt $($tail:tt)*]) => {
                    impl_tuple!(@variants [$($head_T $head_I)* $next_T $next_I] [$($head_T $head_I)* $next_T $next_I]);
                    impl_tuple!(@all [$($head_T $head_I)* $next_T $next_I] [$($tail)*]);
                };
                (@all [$($head_T:ident $head_I:tt)*] []) => {};
                (@variants [$($AllT:ident $AllI:tt)+] [$CurrT:ident $CurrI:tt $($AfterT:ident $AfterI:tt)*]) => {
                    impl<$($AllT),+> crate::HasField<{ crate::STRUCT_VARIANT_ID }, { crate::ident_id!($CurrI) }> for ($($AllT,)+) {
                        type Type = $CurrT;
                    }
                    impl_tuple!(@variants [$($AllT $AllI)+] [$($AfterT $AfterI)*]);
                };
                (@variants [$($AllT:ident $AllI:tt)+] []) => {};
            }

            const _: () = unsafe {
                impl_tuple! { A 0, B 1 };
            };
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2021, false);
    ex.expand_header_types(&mut syn, 32).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| matches!(ex.arena.kind(i), k::FN_BODY | concorde_syntax::ast::CONST_INIT) && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let const_args: Vec<(usize, u32, String)> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == concorde_syntax::ast::CONST_ARG && !ex.is_dead(i))
        .map(|i| {
            (
                i,
                ex.arena.size[i],
                tokens_to_string(&ex.toks, &ex.src, &ex.syms, ex.arena.tok_lo[i] as usize, ex.arena.tok_hi[i] as usize),
            )
        })
        .collect();
    let e_macros: Vec<(usize, bool, String)> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == concorde_syntax::ast::E_MACRO && !ex.is_dead(i))
        .map(|i| {
            (
                i,
                ex.exp_of.contains_key(&(i as u32)),
                tokens_to_string(&ex.toks, &ex.src, &ex.syms, ex.arena.tok_lo[i] as usize, ex.arena.tok_hi[i] as usize),
            )
        })
        .collect();
    assert!(
        const_args.iter().all(|(_, _, s)| !s.contains("ident_id")),
        "const_args still contain unexpanded ident_id!: const_args={const_args:?} e_macros={e_macros:?}"
    );
}

#[test]
fn n0_future_derive_default_helper_preserved_across_pin_project_attr() {
    use concorde_expand::procmacro::{ATTR, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text};
    use std::sync::{Arc, Mutex};

    let pm_decls = vec![
        PmDecl { name: "pin_project".into(), kind: ATTR, index: 0, attrs: vec![] },
        PmDecl { name: "pin_project_inner".into(), kind: ATTR, index: 1, attrs: vec![] },
    ];
    let pm_src = stub_text(&pm_decls);
    let app_src = r#"
        use pm_pin::{pin_project, pin_project_inner};

        #[derive(Default, Debug)]
        #[pin_project]
        pub enum MaybeFuture<T> {
            Some(T),
            #[default]
            None,
        }

        // Negative case: `#[default]` without `#[derive(Default)]` must still be rejected.
        pub enum MissingDefaultDerive {
            #[default]
            A,
        }
    "#;

    let (mut ex, mut syn) = multi_crate_pm(
        &[&pm_src, app_src],
        &[("pm_pin", 2021, 0, &[]), ("app", 2021, 1, &[("pm_pin", 0)])],
    );

    struct PinHost;
    impl PmHost for PinHost {
        fn expand(
            &mut self,
            index: u32,
            globals: [PmSpan; 3],
            _attr: Option<&[PmTok]>,
            input: &[PmTok],
            cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            match index {
                // First attr macro chains through a second attr macro (matching `pin-project` -> `__private::pin_project`).
                0 => {
                    let mut out = cx.lex("#[pm_pin::pin_project_inner]", globals[1])?;
                    out.extend_from_slice(input);
                    Ok(PmOut { tokens: Ok(out), diags: vec![] })
                }
                // Second attr macro re-emits the enum preserving `#[default]` on `None` (without `#[derive(Default)]`).
                1 => Ok(PmOut { tokens: Ok(input.to_vec()), diags: vec![] }),
                _ => unreachable!(),
            }
        }
    }

    let mut pm_crates = concorde_cpu::FxMap::default();
    pm_crates.insert(0u16, pm_decls);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(PinHost))), pm_crates);
    ex.check_names_from(1);
    ex.start();
    ex.run(&mut syn, 32).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);

    let unknown = ex.unknown_names(false, None);
    assert_eq!(
        unknown.len(),
        1,
        "expected exactly 1 unknown attr (only on MissingDefaultDerive, NOT MaybeFuture): {unknown:?}"
    );
    assert!(unknown[0].1.contains("cannot find attribute `default`"), "unexpected diag: {:?}", unknown[0]);
}

#[test]
fn wave134_block_local_macro_emitted_use_alias_expands_attr_via_block_scan() {
    use concorde_expand::procmacro::{ATTR, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text};
    use std::sync::{Arc, Mutex};

    let decls = vec![PmDecl { name: "my_attr".into(), kind: ATTR, index: 0, attrs: vec![] }];
    let stub = stub_text(&decls);
    let app_src = r#"
macro_rules! emit_use {
    () => {
        use pm_impl::my_attr as local_alias;
    };
}
macro_rules! emit_item {
    () => {
        #[local_alias]
        fn inner_from_macro() -> u32 { 7 }
    };
}
pub fn outer() -> u32 {
    emit_item!();
    emit_use!();
    #[local_alias]
    fn inner_direct() -> u32 { 1 }
    inner_direct() + inner_from_macro()
}
"#;
    let (mut ex, mut syn) = multi_crate_pm(
        &[&stub, app_src],
        &[("pm_impl", 2021, 0, &[]), ("app", 2021, 1, &[("pm_impl", 0)])],
    );
    let hits = Arc::new(Mutex::new(0usize));
    struct Host(Arc<Mutex<usize>>);
    impl PmHost for Host {
        fn expand(
            &mut self,
            _index: u32,
            _globals: [PmSpan; 3],
            _attr: Option<&[PmTok]>,
            input: &[PmTok],
            _cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            *self.0.lock().unwrap() += 1;
            Ok(PmOut { tokens: Ok(input.to_vec()), diags: vec![] })
        }
    }
    let mut pm_crates = concorde_cpu::FxMap::default();
    pm_crates.insert(0u16, decls);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(Host(hits.clone())))), pm_crates);

    ex.start();
    ex.run(&mut syn, 32).unwrap();
    // Parse bodies and expand body macros (exercises `attr_scan_blocks` on block-local `use` aliases).
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert_eq!(*hits.lock().unwrap(), 2, "both direct & macro-emitted #[local_alias] items must expand");
}

#[test]
fn wave134_macro_rules_deferred_fn_body_materialized_for_attr_proc_macro_like_async_trait() {
    use concorde_expand::procmacro::{ATTR, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, stub_text, tag};
    use std::sync::{Arc, Mutex};

    let decls = vec![PmDecl { name: "async_trait".into(), kind: ATTR, index: 0, attrs: vec![] }];
    let stub = stub_text(&decls);
    let app_src = r#"
pub trait T1 {
    fn id(&self) -> i32;
}
macro_rules! impl_t1 {
    ($ty:ty, $id:expr) => {
        #[pm_impl::async_trait]
        impl T1 for $ty {
            fn id(&self) -> i32 {
                $id
            }
        }
    };
}
pub struct Foo;
impl_t1!(Foo, 42);
"#;
    let (mut ex, mut syn) = multi_crate_pm(
        &[&stub, app_src],
        &[("pm_impl", 2021, 0, &[]), ("app", 2021, 1, &[("pm_impl", 0)])],
    );
    assert!(ex.opts.defer_bodies, "test must exercise deferred macro_rules fn bodies");
    let saw_42 = Arc::new(Mutex::new(false));
    struct Host(Arc<Mutex<bool>>);
    impl PmHost for Host {
        fn expand(
            &mut self,
            _index: u32,
            _globals: [PmSpan; 3],
            _attr: Option<&[PmTok]>,
            input: &[PmTok],
            _cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            if input.iter().any(|t| t.tag == tag::LIT && t.text == "42") {
                *self.0.lock().unwrap() = true;
            }
            Ok(PmOut { tokens: Ok(input.to_vec()), diags: vec![] })
        }
    }
    let mut pm_crates = concorde_cpu::FxMap::default();
    pm_crates.insert(0u16, decls);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(Host(saw_42.clone())))), pm_crates);

    ex.start();
    ex.run(&mut syn, 32).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert!(
        *saw_42.lock().unwrap(),
        "attribute proc macro must receive materialized deferred macro_rules fn body literal `42`, not empty `{{}}`"
    );
}

#[test]
fn wave135_syn_custom_punctuation_ty_macro_array_len_expands_nested_dollar_crate_macro() {
    let syn_src = r#"
pub mod __private {
    pub struct Span;
    pub trait IntoSpans<T> { fn into_spans(self) -> T; }
}
#[macro_export]
macro_rules! custom_punctuation {
    ($ident:ident, $($tt:tt)+) => {
        pub struct $ident {
            pub spans: $crate::custom_punctuation_repr!($($tt)+),
        }
        pub fn $ident<__S: $crate::__private::IntoSpans<$crate::custom_punctuation_repr!($($tt)+)>>(
            spans: __S,
        ) -> $ident {
            let _validate_len = 0 $(+ $crate::custom_punctuation_len!(strict, $tt))*;
            $ident { spans: $crate::__private::IntoSpans::into_spans(spans) }
        }
    };
}
#[macro_export]
macro_rules! custom_punctuation_repr {
    ($($tt:tt)+) => {
        [$crate::__private::Span; 0 $(+ $crate::custom_punctuation_len!(lenient, $tt))+]
    };
}
#[macro_export]
macro_rules! custom_punctuation_len {
    ($mode:ident, -) => { 1 };
    ($mode:ident, --) => { 2 };
}
"#;
    let user_src = r#"
use syn_like::custom_punctuation;
custom_punctuation!(TwoMinus, --);
"#;
    let (mut ex, mut syn) = multi_crate_pm(
        &[syn_src, user_src],
        &[("syn_like", 2021, 0, &[]), ("bevy_like", 2024, 1, &[("syn_like", 0)])],
    );
    ex.start();
    ex.run(&mut syn, 64).unwrap();
    ex.expand_header_types(&mut syn, 64).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    let unknown = ex.unknown_names(true, None);
    assert!(unknown.is_empty(), "unexpected unknown macro names: {unknown:?}");
    let array_lens: Vec<String> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == 92 && !ex.is_dead(i))
        .map(|i| {
            let (lo, hi) = (ex.arena.tok_lo[i] as usize, ex.arena.tok_hi[i] as usize);
            (lo..hi)
                .map(|j| String::from_utf8_lossy(ex.src.text(ex.toks.lo[j], ex.toks.hi[j])).into_owned())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    assert_eq!(array_lens.len(), 2, "expected 2 header ARRAY_LEN nodes (struct field + fn bound): {array_lens:?}");
    for text in &array_lens {
        assert!(!text.contains("custom_punctuation_len"), "unexpanded macro in ARRAY_LEN: {text}");
        assert!(text.contains("0 + 1 + 1") || text.contains("0 + 2"), "unexpected ARRAY_LEN tokens: {text}");
    }
}

#[test]
fn wave136_x86_64_sse2_avx_xmm_asm_lowers_constant_time_eq_intel_and_att() {
    let src = r#"
        #[rustc_builtin_macro] macro_rules! asm { () => {}; }
        pub struct M128;

        pub fn sse2_cmpeq(a: M128, b: M128) -> M128 {
            let mut c;
            unsafe {
                asm!("pcmpeqb {a}, {b}", a = inlateout(xmm_reg) a => c, b = in(xmm_reg) b,
                    options(pure, nomem, preserves_flags, nostack));
            }
            c
        }
        pub fn avx_cmpeq(a: M128, b: M128) -> M128 {
            let mut c;
            unsafe {
                asm!("vpcmpeqb {c}, {a}, {b}", c = lateout(xmm_reg) c, a = in(xmm_reg) a, b = in(xmm_reg) b,
                    options(pure, nomem, preserves_flags, nostack));
            }
            c
        }
        pub fn sse2_and(a: M128, b: M128) -> M128 {
            let mut c;
            unsafe {
                asm!("pand {a}, {b}", a = inlateout(xmm_reg) a => c, b = in(xmm_reg) b,
                    options(pure, nomem, preserves_flags, nostack));
            }
            c
        }
        pub fn avx_and(a: M128, b: M128) -> M128 {
            let mut c;
            unsafe {
                asm!("vpand {c}, {a}, {b}", c = lateout(xmm_reg) c, a = in(xmm_reg) a, b = in(xmm_reg) b,
                    options(pure, nomem, preserves_flags, nostack));
            }
            c
        }
        pub fn sse2_movemask(a: M128) -> u32 {
            let mut mask;
            unsafe {
                asm!("pmovmskb {mask:e}, {a}", mask = lateout(reg) mask, a = in(xmm_reg) a,
                    options(pure, nomem, preserves_flags, nostack));
            }
            mask
        }
        pub fn avx_movemask(a: M128) -> u32 {
            let mut mask;
            unsafe {
                asm!("vpmovmskb {mask:e}, {a}", mask = lateout(reg) mask, a = in(xmm_reg) a,
                    options(pure, nomem, preserves_flags, nostack));
            }
            mask
        }
        pub fn att_ops(a: M128, b: M128) -> u32 {
            let mut c;
            let mut d;
            let mut e;
            let mut mask;
            unsafe {
                asm!("por {b}, {a}", b = in(xmm_reg) b, a = inlateout(xmm_reg) a => c, options(att_syntax, nostack));
                asm!("vpxor {b}, {a}, {out}", b = in(xmm_reg) b, a = in(xmm_reg) c, out = lateout(xmm_reg) d,
                    options(att_syntax, nostack));
                asm!("vpcmpeqd {b}, {a}, {out}", b = in(xmm_reg) b, a = in(xmm_reg) d, out = lateout(xmm_reg) e,
                    options(att_syntax, nostack));
                asm!("pmovmskb {src}, {dst:e}", src = in(xmm_reg) e, dst = lateout(reg) mask,
                    options(att_syntax, nostack));
            }
            mask
        }
        pub fn ymm_falls_back(a: M128, b: M128) -> M128 {
            let mut c;
            unsafe {
                asm!("vpand {c}, {a}, {b}", c = lateout(ymm_reg) c, a = in(ymm_reg) a, b = in(ymm_reg) b);
            }
            c
        }
    "#;
    let (mut ex, mut syn) = expand_snippet(src, 2021, false);
    ex.opts.target_x86_64 = true;
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN_BODY && ex.arena.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 8);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "expand diags: {:?}", ex.diags);
    assert!(ex.inline_asms.is_empty());
    let mut exps: Vec<String> = Vec::new();
    for e in &ex.expansions {
        let (lo, hi) = if e.lo < e.hi {
            (e.lo as usize, e.hi as usize)
        } else if e.root != concorde_expand::arena::NONE {
            let r = e.root as usize;
            (ex.arena.tok_lo[r] as usize, ex.arena.tok_hi[r] as usize)
        } else {
            continue;
        };
        exps.push(tokens_to_string(&ex.toks, &ex.src, &ex.syms, lo, hi));
    }
    assert_eq!(exps.len(), 11);
    for (idx, exp) in exps[..10].iter().enumerate() {
        assert!(!exp.contains("MaybeUninit"), "SSE2/AVX xmm op #{idx} fell back to MaybeUninit: {exp}");
    }
    assert!(exps[0].contains("_mm_cmpeq_epi8"), "pcmpeqb: {}", exps[0]);
    assert!(exps[1].contains("_mm_cmpeq_epi8"), "vpcmpeqb: {}", exps[1]);
    assert!(exps[2].contains("_mm_and_si128"), "pand: {}", exps[2]);
    assert!(exps[3].contains("_mm_and_si128"), "vpand: {}", exps[3]);
    assert!(exps[4].contains("_mm_movemask_epi8"), "pmovmskb: {}", exps[4]);
    assert!(exps[5].contains("_mm_movemask_epi8"), "vpmovmskb: {}", exps[5]);
    assert!(exps[6].contains("_mm_or_si128"), "att por: {}", exps[6]);
    assert!(exps[7].contains("_mm_xor_si128"), "att vpxor: {}", exps[7]);
    assert!(exps[8].contains("_mm_cmpeq_epi32"), "att vpcmpeqd: {}", exps[8]);
    assert!(exps[9].contains("_mm_movemask_epi8"), "att pmovmskb: {}", exps[9]);
    // 256-bit `ymm_reg` must NOT be mis-lowered to 128-bit `_mm_and_si128`.
    assert!(!exps[10].contains("_mm_and_si128"), "ymm_reg must not emit 128-bit _mm_and_si128: {}", exps[10]);
}
