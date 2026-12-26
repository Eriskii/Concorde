//! Expansion inside bodies, on demand.
mod support;
use concorde_expand::arena::k;
use concorde_expand::driver::{CrateInfo, ExpandInput, Expander};
use concorde_expand::syntax_glue::Syn;

fn setup(code: &str) -> (Expander, Syn) {
    let (toks, src, syms) = support::lex(code);
    let mut syn = Syn::new(2).unwrap();
    let p = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
    assert!(p.errors.is_empty(), "{:?}", p.errors);
    let ex = Expander::new(ExpandInput {
        toks,
        src,
        syms,
        arena: p.arena.into_arena(),
        crates: vec![CrateInfo {
            name: "t".into(),
            edition: 2024,
            root: 0,
            cfg: Default::default(),
            env: vec![],
            deps: vec![],
        }],
    });
    (ex, syn)
}

#[test]
fn expression_statement_and_pattern_macros_in_a_body() {
    let code = r#"
macro_rules! two { () => { 1 + 1 }; }
macro_rules! decl { ($n:ident) => { let $n = two!(); }; }
macro_rules! pair { ($a:pat, $b:pat) => { ($a, $b) }; }
fn f() {
    decl!(x);
    let pair!(a, b) = (x, 2);
    let y = two!() * a;
}
"#;
    let (mut ex, mut syn) = setup(code);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = ex.arena.children(0).find(|&c| ex.arena.kind(c) == k::FN).unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    assert_eq!(leaves.len(), 1);
    let st = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    // decl!, the two!() inside it, the pattern macro and the second two!().
    assert_eq!(st.invocations, 4, "{st:?}");
    // The parsed body exists and every macro node inside it has an expansion.
    let root = ex.body_root[&leaves[0]] as usize;
    let macros: Vec<usize> = (root..ex.arena.end(root))
        .filter(|&i| matches!(ex.arena.kind(i), k::E_MACRO | k::STMT_MACRO | k::PAT_MACRO))
        .collect();
    assert_eq!(macros.len(), 3);
    for m in macros {
        assert!(ex.exp_of.contains_key(&(m as u32)), "node {m} of kind {} not expanded", ex.arena.kind(m));
    }
    // Every expansion is parsed with the entry point of its position: `two!()` in `let y = two!() * a` is the
    // expression `1 + 1`, the pattern macro a tuple pattern, `decl!(x)` a `let` statement.
    let root_kinds = |name: &str, nth: usize| -> u16 {
        let mut found = ex
            .exp_of
            .iter()
            .filter(|(n, _)| {
                ex.sym_text(
                    ex.arena.payload
                        [ex.arena.children(**n as usize).find(|&c| ex.arena.kind(c) == k::PATH_SEG).unwrap()],
                ) == name
            })
            .map(|(n, e)| (*n, *e))
            .collect::<Vec<_>>();
        found.sort();
        ex.arena.kind(ex.expansions[found[nth].1 as usize].root as usize)
    };
    assert_eq!(root_kinds("pair", 0), k::PAT_TUPLE);
    assert_eq!(root_kinds("decl", 0), k::STMT_LET);
    let two: Vec<u16> = (0..2).map(|i| root_kinds("two", i)).collect();
    assert!(two.contains(&k::E_BINARY), "{two:?}");
}

fn expand_function(code: &str) -> Expander {
    let (mut ex, mut syn) = setup(code);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let f = ex.arena.children(0).find(|&c| ex.arena.kind(c) == k::FN).unwrap();
    let leaves = ex.body_leaves(f as u32);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    ex
}

#[test]
fn forwarded_statement_can_introduce_bindings_and_items() {
    let ex = expand_function(r#"
macro_rules! pair { () => { let x = 1; let y = x; }; }
macro_rules! local { () => { fn inner() {} }; }
macro_rules! invoke { ($e:expr) => { if true { $e; } }; }
fn f() { invoke!(pair!()); invoke!(local!()); }
"#);
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    let a = &ex.arena;
    let mut roots = vec![];
    for s in 0..a.len() {
        if let Some(m) = a.statement_macro(s) {
            let mut r = ex.expansions[ex.exp_of[&(m as u32)] as usize].root as usize;
            while r < a.len() && a.parent[r] == m as u32 {
                roots.push(a.kind(r));
                r = a.end(r);
            }
        }
    }
    assert_eq!(roots, [k::STMT_LET, k::STMT_LET, k::FN]);
}

#[test]
fn bare_macro_at_end_of_statement_list_keeps_statement_position() {
    // 1. Direct chained form (may collapse in token space onto `STMT_MACRO`): still expands cleanly to `[NONE, STMT_LET]`.
    let ex = expand_function(r#"
macro_rules! empty { () => {}; }
macro_rules! outer { () => { empty!() }; }
macro_rules! declare { () => { let x = 1; x }; }
macro_rules! chain { () => { declare!() }; }
fn f() -> i32 { outer!(); chain!{} }
"#);
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "{:?}", ex.syntax_errors);
    let a = &ex.arena;
    let stmt_roots: Vec<_> = (0..a.len())
        .filter_map(|i| {
            let m = a.statement_macro(i).or_else(|| (a.kind(i) == k::STMT_MACRO).then_some(i))?;
            let &e = ex.exp_of.get(&(m as u32))?;
            Some(ex.expansions[e as usize].root)
        })
        .collect();
    assert_eq!(stmt_roots.len(), 2);
    assert_eq!(stmt_roots[0], concorde_expand::arena::NONE);
    assert_eq!(a.kind(stmt_roots[1] as usize), k::STMT_LET);

    // 2. Unchained `STMT_EXPR(E_MACRO)` form (`#[allow(unused)]` disables token-space chaining): exercises
    //    `Arena::statement_macro` directly on `STMT_EXPR` roots appended outside their parent's original subtree.
    let ex2 = expand_function(r#"
macro_rules! empty { () => {}; }
macro_rules! outer { () => { #[allow(unused)] empty!() }; }
macro_rules! declare { () => { let x = 1; x }; }
macro_rules! chain { () => { #[allow(unused)] declare!() }; }
fn f() -> i32 { outer!(); chain!{} }
"#);
    assert!(ex2.diags.is_empty(), "{:?}", ex2.diags);
    assert!(ex2.syntax_errors.is_empty(), "{:?}", ex2.syntax_errors);
    let a2 = &ex2.arena;
    let roots2: Vec<_> = (0..a2.len())
        .filter_map(|i| a2.statement_macro(i))
        .map(|m| ex2.expansions[ex2.exp_of[&(m as u32)] as usize].root)
        .collect();
    assert_eq!(roots2.len(), 2);
    assert_eq!(roots2[0], concorde_expand::arena::NONE);
    assert_eq!(a2.kind(roots2[1] as usize), k::STMT_LET);
}

#[test]
fn macro_tail_delimiters_determine_the_fragment() {
    let ex = expand_function(r#"
macro_rules! pair { () => { let x = 1; x }; }
fn f() -> i32 { pair!{} }
"#);
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.expansions.iter().any(|e| ex.arena.kind(e.root as usize) == k::STMT_LET));

    let ex = expand_function(r#"
macro_rules! value { () => { 1 + 2 }; }
macro_rules! forward { ($e:expr) => { $e }; }
fn f() -> i32 { forward!(value!()) }
"#);
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.expansions.iter().any(|e| ex.arena.kind(e.root as usize) == k::E_BINARY));
}

#[test]
fn statements_do_not_cross_expression_boundaries() {
    for body in ["let _ = $e;", "($e);", "$e", "$e + 1;", "f($e);", "{ pair!() }"] {
        let code = format!(
            "macro_rules! pair {{ () => {{ let x = 1; x }}; }}
             macro_rules! invoke {{ ($e:expr) => {{ {body} }}; }}
             fn f() {{ invoke!(pair!()); }}"
        );
        let ex = expand_function(&code);
        assert!(!ex.syntax_errors.is_empty(), "unexpectedly accepted {body}");
    }
    let ex = expand_function("macro_rules! pair { () => { let x = 1; x }; } fn f() { pair!() }");
    assert!(!ex.syntax_errors.is_empty(), "unexpectedly accepted a non-braced tail");
}

#[test]
fn k_hash_builtin_parses_in_body_while_keeping_variable_k() {
    let ex = expand_function(
        r#"
fn f(k: u32) -> usize {
    let _ = k + 1;
    let k#deref(x) = k;
    let _ = x;
    const { k#offset_of(Self, Some.0) }
}
"#,
    );
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "{:?}", ex.syntax_errors);
    let kinds: Vec<u16> = (0..ex.arena.len()).map(|i| ex.arena.kind(i)).collect();
    assert!(kinds.contains(&concorde_syntax::ast::E_BUILTIN), "expected E_BUILTIN for k#offset_of");
    assert!(kinds.contains(&concorde_syntax::ast::PAT_BOX), "expected PAT_BOX for k#deref");
}

#[test]
fn forwarded_expr_matches_single_opaque_tt_in_body() {
    let ex = expand_function(
        r#"
macro_rules! probe {
    (x) => { 10u32 };
    ($i:ident) => { 20u32 };
    ($t:tt) => { 30u32 };
    ($($t:tt)*) => { 40u32 };
}
macro_rules! fwd { ($e:expr) => { probe!($e) }; }
fn f() -> (u32, u32, u32) { (fwd!(x), fwd!(a::b), fwd!({ 3 })) }
"#,
    );
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "{:?}", ex.syntax_errors);
    let lits: Vec<String> = ex
        .expansions
        .iter()
        .filter_map(|e| {
            let r = e.root as usize;
            (e.root != concorde_expand::arena::NONE && ex.arena.kind(r) == k::E_LIT).then(|| {
                let t = ex.arena.payload[r] as usize;
                String::from_utf8_lossy(ex.src.text(ex.toks.lo[t], ex.toks.hi[t])).into_owned()
            })
        })
        .collect();
    assert_eq!(lits, ["30u32", "30u32", "30u32"]);
}

#[test]
fn format_args_becomes_a_dedicated_node() {
    let code = r#"
#[rustc_builtin_macro]
macro_rules! format_args { ($($t:tt)*) => {}; }
fn f(x: u32) { let s = format_args!("{} and {x:?} {0:>5}", x + 1); }
"#;
    let (mut ex, mut syn) = setup(code);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = ex.arena.children(0).find(|&c| ex.arena.kind(c) == k::FN).unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    let node = (0..ex.arena.len()).find(|&i| ex.arena.kind(i) == k::E_FORMAT_ARGS).expect("an E_FORMAT_ARGS node");
    let f = &ex.formats[ex.arena.payload[node] as usize];
    // `x + 1` and the captured `x` are the two children.
    assert_eq!(f.n_args, 2);
    assert_eq!(ex.arena.children(node).count(), 2);
    use concorde_expand::builtins::format::{Count, FmtTrait, Piece};
    let args: Vec<_> = f.pieces.iter().filter_map(|p| if let Piece::Arg(a) = p { Some(a) } else { None }).collect();
    assert_eq!(args.len(), 3);
    assert_eq!((args[0].arg, args[0].trait_), (0, FmtTrait::Display));
    assert_eq!((args[1].arg, args[1].trait_), (1, FmtTrait::Debug));
    assert_eq!((args[2].arg, args[2].align, args[2].width), (0, 3, Count::Lit(5)));
}

#[test]
fn invisible_groups_are_marked() {
    let code = "macro_rules! sq { ($e:expr) => { $e * $e }; }\nfn f() { let y = sq!(1 + 2); let z = (3); }\n";
    let (mut ex, mut syn) = setup(code);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = ex.arena.children(0).find(|&c| ex.arena.kind(c) == k::FN).unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    let a = &ex.arena;
    let parens: Vec<(bool, usize)> = (0..a.len())
        .filter(|&i| a.kind(i) == k::E_PAREN)
        .map(|i| (a.flags(i) & concorde_expand::arena::F_PAREN_INVISIBLE != 0, i))
        .collect();
    // `(1 + 2) * (1 + 2)` has two invisible groups; the written `(3)` is an ordinary one.
    assert_eq!(parens.iter().filter(|p| p.0).count(), 2, "{parens:?}");
    assert_eq!(parens.iter().filter(|p| !p.0).count(), 1, "{parens:?}");
}

#[test]
fn body_token_space_macro_chaining_collapses_rounds_and_preserves_semis() {
    let code = r#"
macro_rules! push_one {
    ($v:ident, $x:expr) => { $v += $x; };
}
macro_rules! quote_step {
    ($v:ident) => {};
    ($v:ident, $head:expr $(, $tail:expr)*) => {
        push_one!($v, $head);
        quote_step!($v $(, $tail)*);
    };
}
macro_rules! chain_expr_3 { ($x:expr) => { $x + 10 }; }
macro_rules! chain_expr_2 { ($x:expr) => { chain_expr_3!($x) }; }
macro_rules! chain_expr_1 { ($x:expr) => { chain_expr_2!($x) }; }
macro_rules! void_semi { ($v:ident) => { $v = 1 }; }
macro_rules! wrap_void { ($v:ident) => { void_semi!($v); }; }
fn f() -> u32 {
    let mut acc = 0u32;
    quote_step!(acc, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
    wrap_void!(acc);
    chain_expr_1!(acc)
}
"#;
    let (mut ex, mut syn) = setup(code);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = ex.arena.children(0).find(|&c| ex.arena.kind(c) == k::FN).unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    assert_eq!(leaves.len(), 1);
    let st = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "{:?}", ex.syntax_errors);
    // All 12 recursive `quote_step!` + `push_one!` calls, `wrap_void!` -> `void_semi!`, and 3-deep `chain_expr_1!`
    // collapse into a SINGLE body expansion round!
    assert_eq!(st.rounds, 1, "expected 1 round via token-space chaining, got {st:?}");
    // Every `push_one!` emitted `acc += N;` (`E_ASSIGN_OP` inside `STMT_SEMI`), and `wrap_void!` preserved its `;`.
    let assign_ops = (0..ex.arena.len()).filter(|&i| ex.arena.kind(i) == k::E_ASSIGN_OP).count();
    assert_eq!(assign_ops, 12, "expected 12 `acc += N` ops from quote_step!");
    let assigns = (0..ex.arena.len()).filter(|&i| ex.arena.kind(i) == k::E_ASSIGN).count();
    assert_eq!(assigns, 1, "expected 1 `acc = 1` from wrap_void!");
    let bins = (0..ex.arena.len()).filter(|&i| ex.arena.kind(i) == k::E_BINARY).count();
    assert_eq!(bins, 1, "expected 1 `acc + 10` from chain_expr_1!");
}

#[test]
fn wave100_location_and_cfg_builtins_direct_lits_exact_across_4kib() {
    let mut code = String::from(
        "#[rustc_builtin_macro] macro_rules! file { () => {}; }\n\
         #[rustc_builtin_macro] macro_rules! line { () => {}; }\n\
         #[rustc_builtin_macro] macro_rules! column { () => {}; }\n\
         #[rustc_builtin_macro] macro_rules! module_path { () => {}; }\n\
         #[rustc_builtin_macro] macro_rules! cfg { ($($t:tt)*) => {}; }\n\
         #[rustc_builtin_macro] macro_rules! concat { ($($t:tt)*) => {}; }\n\
         mod inner {\n",
    );
    // Push > 5 KiB of lines so `line_blocks` (2 KiB stride) exercises multiple block boundaries.
    for i in 0..90 {
        code.push_str(&format!("    // padding line {i:03}: 0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ\n"));
    }
    let line_num = code.bytes().filter(|&b| b == b'\n').count() + 1;
    code.push_str(
        "    fn probe() {\n\
             let f1 = file!();\n\
             let f2 = file!();\n\
             let l1 = line!();\n\
             let c1 = column!();\n\
             let m1 = module_path!();\n\
             let m2 = module_path!();\n\
             let g1 = cfg!(feature = \"on\");\n\
             let g2 = cfg!(feature = \"off\");\n\
             let k1 = concat!(file!(), \":\", line!(), \":\", module_path!());\n\
         }\n\
         }\n",
    );
    let (mut ex, mut syn) = setup(&code);
    ex.files.push(concorde_expand::driver::FileMeta { path: std::path::PathBuf::from("/proj/src/lib.rs"), start: 0 });
    ex.user_root = Some((std::path::PathBuf::from("/proj/src/lib.rs"), "src/lib.rs".into()));
    ex.crates[0].cfg.set.insert("feature=on".into());
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = (0..ex.arena.len()).find(|&i| ex.arena.kind(i) == k::FN).unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    assert_eq!(leaves.len(), 1);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "{:?}", ex.syntax_errors);

    let lit_text_of = |ex: &Expander, var_name: &str| -> String {
        let root = ex.body_root[&leaves[0]] as usize;
        for i in root..ex.arena.end(root) {
            if ex.arena.kind(i) == k::STMT_LET {
                let has_var = (i..ex.arena.end(i))
                    .any(|j| ex.arena.payload[j] != concorde_expand::arena::NONE && ex.sym_text(ex.arena.payload[j]) == var_name);
                if has_var {
                    let mac = (i..ex.arena.end(i)).find(|&j| ex.arena.kind(j) == k::E_MACRO).unwrap();
                    let exp = ex.exp_of[&(mac as u32)] as usize;
                    let r = ex.expansions[exp].root as usize;
                    assert_eq!(ex.arena.kind(r), k::E_LIT, "expected E_LIT for {var_name}");
                    let tok = ex.arena.payload[r] as usize;
                    if ex.toks.kind[tok] == concorde_expand::tok::kind::IDENT {
                        return ex.sym_text(ex.toks.aux[tok]);
                    }
                    return String::from_utf8_lossy(ex.src.text(ex.toks.lo[tok], ex.toks.hi[tok])).into_owned();
                }
            }
        }
        panic!("missing let {var_name}");
    };
    assert_eq!(lit_text_of(&ex, "f1"), "\"src/lib.rs\"");
    assert_eq!(lit_text_of(&ex, "f2"), "\"src/lib.rs\"");
    assert_eq!(lit_text_of(&ex, "l1"), (line_num + 3).to_string());
    assert_eq!(lit_text_of(&ex, "c1"), "10");
    assert_eq!(lit_text_of(&ex, "m1"), "\"t::inner\"");
    assert_eq!(lit_text_of(&ex, "m2"), "\"t::inner\"");
    assert_eq!(lit_text_of(&ex, "g1"), "true");
    assert_eq!(lit_text_of(&ex, "g2"), "false");
    assert_eq!(lit_text_of(&ex, "k1"), format!("\"src/lib.rs:{}:t::inner\"", line_num + 9));
}

#[test]
fn wave100_mixed_stmt_tt_muncher_quote_each_token_collapses_into_one_round() {
    // Mimics `quote::quote_each_token!`: each recursive step emits a plain `;`-terminated statement followed by a
    // tail-recursive statement macro call across 310 tokens (previously 310 body expansion rounds).
    let mut args = String::new();
    for i in 0..310 {
        if i > 0 {
            args.push_str(", ");
        }
        args.push_str(&i.to_string());
    }
    let code = format!(
        "macro_rules! quote_each {{\n\
             ($s:ident) => {{}};\n\
             ($s:ident, $head:expr) => {{ $s += $head; }};\n\
             ($s:ident, $head:expr, $($tail:expr),+) => {{\n\
                 $s += $head;\n\
                 quote_each!($s, $($tail),+);\n\
             }};\n\
         }}\n\
         fn f() -> u32 {{\n\
             let mut s = 0u32;\n\
             quote_each!(s, {args});\n\
             s\n\
         }}\n"
    );
    let (mut ex, mut syn) = setup(&code);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = ex.arena.children(0).find(|&c| ex.arena.kind(c) == k::FN).unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    assert_eq!(leaves.len(), 1);
    let st = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "{:?}", ex.syntax_errors);
    assert_eq!(st.rounds, 1, "expected 310-step mixed stmt TT-muncher to collapse into 1 round, got {st:?}");
    let assign_ops = (0..ex.arena.len()).filter(|&i| ex.arena.kind(i) == k::E_ASSIGN_OP).count();
    assert_eq!(assign_ops, 310, "expected all 310 `s += N;` statements");
}

#[test]
fn wave101_batched_load_macro_mods_reads_lexes_parses_multiple_and_empty_files() {
    let dir = std::env::temp_dir().join(format!("concorde-w101-mods-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    let root_path = dir.join("lib.rs");
    std::fs::write(dir.join("a.rs"), "pub fn fa() -> u32 { 1 }\n").unwrap();
    std::fs::write(dir.join("empty.rs"), "// comment only\n").unwrap();
    std::fs::write(dir.join("b.rs"), "macro_rules! mk { () => { pub fn fb() -> u32 { 2 } }; }\nmk!();\n").unwrap();
    std::fs::write(dir.join("sub").join("custom.rs"), "pub fn fd() -> u32 { 3 }\n").unwrap();
    let code = r#"
        macro_rules! load_all {
            () => {
                mod a;
                mod empty;
                mod b;
                #[path = "sub/custom.rs"]
                mod d;
            };
        }
        load_all!();
    "#;
    std::fs::write(&root_path, code).unwrap();
    let (mut ex, mut syn) = setup(code);
    ex.files.push(concorde_expand::driver::FileMeta { path: root_path, start: 0 });
    ex.mod_resolver = Some(concorde_expand::driver::ModResolver::new(|_, _| None));
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "{:?}", ex.syntax_errors);
    assert_eq!(ex.mod_root.len(), 4, "all 4 macro-generated mods (incl. empty) must be linked");
    let fn_names: Vec<String> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == k::FN)
        .map(|i| ex.sym_text(ex.arena.payload[i]))
        .collect();
    for want in ["fa", "fb", "fd"] {
        assert!(fn_names.iter().any(|s| s == want), "missing fn {want} in {fn_names:?}");
    }
}

#[test]
fn wave102_ext_lit_stringify_concat_env_and_parallel_unknown_names() {
    let mut code = String::from(
        "#[rustc_builtin_macro] macro_rules! stringify { ($($t:tt)*) => {}; }\n\
         #[rustc_builtin_macro] macro_rules! concat { ($($t:tt)*) => {}; }\n\
         #[rustc_builtin_macro] macro_rules! env { ($($t:tt)*) => {}; }\n\
         macro_rules! piece { () => { \"_dyn\" }; }\n\
         fn probe(s: &str) {\n\
             let a = stringify!(foo + 1);\n\
             let b = concat!(\"hi\", \"_\", 42, true);\n\
             let c = env!(\"W102_TEST_ENV\");\n\
             let d = concat!(\"eager\", piece!());\n\
             match s {\n\
                 concat!(\"p\", \"at\") => {}\n\
                 _ => {}\n\
             }\n\
         }\n",
    );
    // Add 140 `#[cfg_attr(all(), inline)]` + 1 unknown attr so `unknown_names` takes the parallel path (`>= 128`).
    for i in 0..140 {
        code.push_str(&format!("#[cfg_attr(all(), inline)]\nfn helper_{i}() {{}}\n"));
    }
    code.push_str("#[no_such_attr_w102]\nfn bad_attr_fn() {}\n");

    let (mut ex, mut syn) = setup(&code);
    ex.crates[0].env.push(("W102_TEST_ENV".into(), "ok\"val".into()));
    ex.check_names_from(0);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = (0..ex.arena.len())
        .find(|&i| ex.arena.kind(i) == k::FN && ex.sym_text(ex.arena.payload[i]) == "probe")
        .unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    assert_eq!(leaves.len(), 1);
    ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "{:?}", ex.syntax_errors);

    let lit_text_of = |ex: &Expander, var_name: &str| -> String {
        let root = ex.body_root[&leaves[0]] as usize;
        for i in root..ex.arena.end(root) {
            if ex.arena.kind(i) == k::STMT_LET {
                let has_var = (i..ex.arena.end(i))
                    .any(|j| ex.arena.payload[j] != concorde_expand::arena::NONE && ex.sym_text(ex.arena.payload[j]) == var_name);
                if has_var {
                    let mac = (i..ex.arena.end(i)).find(|&j| ex.arena.kind(j) == k::E_MACRO).unwrap();
                    let exp = ex.exp_of[&(mac as u32)] as usize;
                    let r = ex.expansions[exp].root as usize;
                    assert_eq!(ex.arena.kind(r), k::E_LIT, "expected E_LIT for {var_name}");
                    let tok = ex.arena.payload[r] as usize;
                    return String::from_utf8_lossy(ex.src.text(ex.toks.lo[tok], ex.toks.hi[tok])).into_owned();
                }
            }
        }
        panic!("missing let {var_name}");
    };
    assert_eq!(lit_text_of(&ex, "a"), "\"foo + 1\"");
    assert_eq!(lit_text_of(&ex, "b"), "\"hi_42true\"");
    assert_eq!(lit_text_of(&ex, "c"), "\"ok\\\"val\"");
    assert_eq!(lit_text_of(&ex, "d"), "\"eager_dyn\"");

    let unknown = ex.unknown_names(true, None);
    assert_eq!(unknown.len(), 1, "expected only #[no_such_attr_w102] unknown, got {unknown:?}");
    assert!(unknown[0].1.contains("no_such_attr_w102"), "{unknown:?}");
}

#[test]
fn wave107_outer_brace_expr_and_stmt_chaining_and_local_macro_guard() {
    // 1. `quote!`-style `ENTRY_EXPR` macro expanding to `{ let mut s = 0; munch!(s, ...); s }` must collapse into
    //    1 body round via outer-brace unwrapping (and recursive `{ inner!(...) }` too).
    let mut code = String::from(
        "macro_rules! munch {\n\
             ($s:ident,) => {};\n\
             ($s:ident, $x:literal, $($rest:literal,)*) => { $s += $x; munch!($s, $($rest,)*); };\n\
         }\n\
         macro_rules! wrap_expr {\n\
             ($($x:literal),*) => {{ let mut s = 0u32; munch!(s, $($x,)*); s }};\n\
         }\n\
         macro_rules! nested_brace {\n\
             ($($x:literal),*) => {{ wrap_expr!($($x),*) }};\n\
         }\n\
         fn expr_chain() -> u32 {\n\
             let v = nested_brace!(",
    );
    for i in 1..=40 {
        if i > 1 {
            code.push_str(", ");
        }
        code.push_str(&i.to_string());
    }
    code.push_str(");\n    v\n}\n");

    let (mut ex, mut syn) = setup(&code);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = (0..ex.arena.len())
        .find(|&i| ex.arena.kind(i) == k::FN && ex.sym_text(ex.arena.payload[i]) == "expr_chain")
        .unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    let st = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "{:?}", ex.syntax_errors);
    assert_eq!(st.rounds, 1, "expected nested outer-brace ENTRY_EXPR TT-muncher to finish in 1 round, got {st:?}");
    let assign_ops = (0..ex.arena.len()).filter(|&i| ex.arena.kind(i) == k::E_ASSIGN_OP).count();
    assert_eq!(assign_ops, 40, "expected all 40 `s += N;` statements");

    // 2. Soundness guard: a local `macro_rules!` following a brace-terminated item (`fn helper() {}`) inside an
    //    outer-brace macro output must NOT be mis-chained against an outer macro of the same name.
    let guard_code = r#"
        macro_rules! shadowed { () => { 111u32 }; }
        macro_rules! with_local {
            () => {{
                fn helper() {}
                macro_rules! shadowed { () => { 222u32 }; }
                let _x = 0;
                shadowed!()
            }};
        }
        fn check_shadow() -> u32 {
            with_local!()
        }
    "#;
    let (mut ex2, mut syn2) = setup(guard_code);
    ex2.start();
    ex2.run(&mut syn2, 8).unwrap();
    let f2 = (0..ex2.arena.len())
        .find(|&i| ex2.arena.kind(i) == k::FN && ex2.sym_text(ex2.arena.payload[i]) == "check_shadow")
        .unwrap() as u32;
    let l2 = ex2.body_leaves(f2);
    let st2 = ex2.expand_bodies(&mut syn2, &l2).unwrap();
    assert!(ex2.diags.is_empty(), "{:?}", ex2.diags);
    assert!(ex2.syntax_errors.is_empty(), "{:?}", ex2.syntax_errors);
    assert!(st2.rounds >= 2, "local macro_rules! block must fall back to normal rounds, got {st2:?}");
    let lits: Vec<String> = (0..ex2.arena.len())
        .filter(|&i| ex2.arena.kind(i) == k::E_LIT)
        .map(|i| {
            let tok = ex2.arena.payload[i] as usize;
            String::from_utf8_lossy(ex2.src.text(ex2.toks.lo[tok], ex2.toks.hi[tok])).into_owned()
        })
        .collect();
    assert!(lits.iter().any(|s| s == "222u32"), "expected inner shadowed!() -> 222u32, got {lits:?}");
    assert!(!lits.iter().any(|s| s == "111u32"), "must NOT resolve to outer shadowed!() -> 111u32, got {lits:?}");
}

#[test]
fn wave108_zero_arg_format_args_bypasses_parser_and_preserves_inlining() {
    use concorde_expand::builtins::format::Piece;
    let code = r#"
        #[rustc_builtin_macro] macro_rules! format_args { ($($t:tt)*) => {}; }
        #[rustc_builtin_macro] macro_rules! format_args_nl { ($($t:tt)*) => {}; }
        #[rustc_builtin_macro] macro_rules! const_format_args { ($($t:tt)*) => {}; }
        fn probe(y: u32) {
            let _a = format_args!("plain literal");
            let _b = format_args_nl!("hello",);
            let _c = const_format_args!("x = {}", 42);
            let _d = format_args!("a: {}", format_args!("b"));
            let _e = format_args!("y = {}", y);
        }
    "#;
    let (mut ex, mut syn) = setup(code);
    ex.start();
    ex.run(&mut syn, 8).unwrap();
    let fnode = (0..ex.arena.len())
        .find(|&i| ex.arena.kind(i) == k::FN && ex.sym_text(ex.arena.payload[i]) == "probe")
        .unwrap() as u32;
    let leaves = ex.body_leaves(fnode);
    let st = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert!(ex.diags.is_empty(), "{:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "{:?}", ex.syntax_errors);
    assert_eq!(st.invocations, 5);
    assert_eq!(ex.formats.len(), 5, "expected 5 FormatArgs records, got {:?}", ex.formats);
    let fmt_nodes: Vec<usize> = (0..ex.arena.len()).filter(|&i| ex.arena.kind(i) == k::E_FORMAT_ARGS).collect();
    assert_eq!(fmt_nodes.len(), 5, "expected 5 E_FORMAT_ARGS nodes");
    let rec_by_var = |var: &str| -> &concorde_expand::builtins::format::FormatArgs {
        let root = ex.body_root[&leaves[0]] as usize;
        for i in root..ex.arena.end(root) {
            if ex.arena.kind(i) == k::STMT_LET
                && (i..ex.arena.end(i))
                    .any(|j| ex.arena.payload[j] != concorde_expand::arena::NONE && ex.sym_text(ex.arena.payload[j]) == var)
            {
                let mac = (i..ex.arena.end(i)).find(|&j| ex.arena.kind(j) == k::E_MACRO).unwrap();
                let exp = ex.exp_of[&(mac as u32)] as usize;
                let r = ex.expansions[exp].root as usize;
                assert_eq!(ex.arena.kind(r), k::E_FORMAT_ARGS);
                return &ex.formats[ex.arena.payload[r] as usize];
            }
        }
        panic!("missing {var}");
    };
    let a = rec_by_var("_a");
    assert_eq!(a.n_args, 0);
    assert_eq!(a.pieces, vec![Piece::Lit("plain literal".into())]);
    let b = rec_by_var("_b");
    assert_eq!(b.n_args, 0);
    assert_eq!(b.pieces, vec![Piece::Lit("hello\n".into())]);
    let c = rec_by_var("_c");
    assert_eq!(c.n_args, 0);
    assert_eq!(c.pieces, vec![Piece::Lit("x = 42".into())]);
    let d = rec_by_var("_d");
    assert_eq!(d.n_args, 0);
    assert_eq!(d.pieces, vec![Piece::Lit("a: b".into())]);
    let e = rec_by_var("_e");
    assert_eq!(e.n_args, 1);
}
