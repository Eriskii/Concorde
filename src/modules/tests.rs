//! Offline unit tests for modules, crate loading, macros, prelude, iterators, and combinators.

use std::fs;
use std::path::PathBuf;

use super::*;
use crate::bytecode::{TOK_GT, TOK_KW_ENUM, TOK_KW_IMPL, TOK_KW_STRUCT, TOK_LBRACE, TOK_LT, TOK_RBRACE, TOK_UNKNOWN};
use crate::bytecode::{TOK_IDENT, fnv1a_32};
use crate::generics::{lex_rust_reference, mangle_name};
use crate::lexer_fast::cpu_reference_lex;

fn test_crate_dir(name: &str) -> PathBuf {
    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target").join("agent_modules").join("test_crates").join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test crate dir");
    dir
}

fn write_src(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dir");
    }
    fs::write(path, content).expect("write test source file");
}

fn assert_lexes_cleanly(code: &str) {
    let toks = cpu_reference_lex(code.as_bytes());
    for (idx, t) in toks.iter().enumerate() {
        assert_ne!(t.0, TOK_UNKNOWN, "TOK_UNKNOWN at token {} (off={}) in rendered output:\n{}", idx, t.1, code);
    }
}

#[test]
fn test_multifile_crate_loader_nested_and_spans() {
    let dir = test_crate_dir("nested_crate");
    let main_rs = dir.join("main.rs");
    let math_rs = dir.join("math.rs");
    let a_b_rs = dir.join("a").join("b.rs");
    let c_mod_rs = dir.join("c").join("mod.rs");
    let c_leaf_rs = dir.join("c").join("leaf.rs");

    write_src(&math_rs, "pub fn add(x: i64, y: i64) -> i64 {\n    x + y\n}\n");
    write_src(&a_b_rs, "pub const MAGIC: i64 = 77;\npub fn get() -> i64 { MAGIC }\n");
    write_src(&c_leaf_rs, "pub fn leaf_val() -> i64 { 9 }\n");
    write_src(&c_mod_rs, "pub mod leaf;\npub fn from_c() -> i64 { leaf::leaf_val() + 1 }\n");
    write_src(
        &main_rs,
        "mod math;\nmod a {\n    pub mod b;\n}\npub mod c;\n\nfn main() -> i64 {\n    math::add(a::b::get(), c::from_c())\n}\n",
    );

    let loaded = load_crate_from_file(&main_rs).expect("load_crate_from_file");
    assert_eq!(loaded.files_loaded.len(), 5);
    assert!(loaded.source.contains("x + y"));
    assert!(loaded.source.contains("MAGIC: i64 = 77"));
    assert!(loaded.source.contains("leaf_val"));

    // Verify FileSpan mapping back to exact file:line:col!
    let add_off = loaded.source.find("x + y").expect("find math body");
    let add_loc = loaded.resolve_offset(add_off).expect("resolve math.rs loc");
    assert_eq!(add_loc.file_path, math_rs);
    assert_eq!(add_loc.line, 2);

    let magic_off = loaded.source.find("77").expect("find a/b.rs MAGIC");
    let magic_loc = loaded.resolve_offset(magic_off).expect("resolve a/b.rs loc");
    assert_eq!(magic_loc.file_path, a_b_rs);
    assert_eq!(magic_loc.line, 1);

    let main_call_off = loaded.source.find("math::add(").expect("find main.rs call");
    let main_loc = loaded.resolve_offset(main_call_off).expect("resolve main.rs loc");
    assert_eq!(main_loc.file_path, main_rs);
    assert_eq!(main_loc.line, 8);

    // Now run full preprocess_crate on the multi-file crate!
    let pre = preprocess_crate(&main_rs).expect("preprocess_crate");
    assert_lexes_cleanly(&pre.source);
    assert!(pre.source.contains("pub fn math__add("), "got:\n{}", pre.source);
    assert!(pre.source.contains("pub const a__b__MAGIC"), "got:\n{}", pre.source);
    assert!(pre.source.contains("pub fn a__b__get()"), "got:\n{}", pre.source);
    assert!(pre.source.contains("pub fn c__leaf__leaf_val()"), "got:\n{}", pre.source);
    assert!(pre.source.contains("c__leaf__leaf_val()"), "got:\n{}", pre.source);
    assert!(pre.source.contains("math__add(a__b__get(), c__from_c())"), "got:\n{}", pre.source);
    assert!(!pre.source.contains("mod math"), "mod wrapper should be stripped:\n{}", pre.source);
}

#[test]
fn test_crate_loader_rust2018_sibling_subdir_and_errors() {
    let dir = test_crate_dir("rust2018_sub");
    let main_rs = dir.join("main.rs");
    let foo_rs = dir.join("foo.rs");
    let foo_bar_rs = dir.join("foo").join("bar.rs");

    write_src(&foo_bar_rs, "pub fn deep() -> i64 { 123 }\n");
    write_src(&foo_rs, "pub mod bar;\npub fn call_deep() -> i64 { bar::deep() }\n");
    write_src(&main_rs, "mod foo;\nfn main() -> i64 { foo::call_deep() }\n");

    let pre = preprocess_crate(&main_rs).expect("preprocess rust2018 sub");
    assert!(pre.source.contains("pub fn foo__bar__deep()"), "got:\n{}", pre.source);
    assert!(pre.source.contains("foo__bar__deep()"), "got:\n{}", pre.source);
    assert!(pre.source.contains("foo__call_deep()"), "got:\n{}", pre.source);

    // Missing module error check
    let missing_rs = dir.join("bad.rs");
    write_src(&missing_rs, "mod does_not_exist;\n");
    let err = load_crate_from_file(&missing_rs).expect_err("expected missing mod error");
    assert!(err.contains("does_not_exist"), "unexpected err: {}", err);
}

#[test]
fn test_use_imports_all_forms_and_module_flattening() {
    let src = r#"
            fn root_bias() -> i64 { 5 }

            pub mod math {
                pub const SCALE: i64 = 10;
                pub struct Point {
                    pub(crate) x: i64,
                    pub y: i64,
                }
                impl Point {
                    pub fn new(x: i64, y: i64) -> Self {
                        Self { x, y }
                    }
                    pub fn sum(&self) -> i64 {
                        self.x + self.y + helper(SCALE)
                    }
                }
                fn helper(x: i64) -> i64 {
                    // Parameter `x` shadows nothing, and local `helper` test below ensures shadowing works!
                    let helper = x + 1;
                    helper
                }
                pub enum Op {
                    Add(i64),
                    Zero,
                }
                pub fn add(a: i64, b: i64) -> i64 { a + b }
                pub fn sub(a: i64, b: i64) -> i64 { a - b }

                pub mod inner {
                    use super::add;
                    use super::super::root_bias;
                    pub fn calc(v: i64) -> i64 {
                        add(v, root_bias()) + super::SCALE
                    }
                }
            }

            pub mod reexport {
                pub use crate::math::add as plus;
            }

            use math::{sub as minus, Point, Op};
            use crate::math::inner as m_in;
            use reexport::plus;
            use std::vec::Vec;

            fn main() -> i64 {
                let p = Point::new(3, 4);
                let q = math::Point { x: 1, y: 2 };
                let o = Op::Add(10);
                let v = match o {
                    Op::Add(n) => n,
                    Op::Zero => 0,
                };
                let _vec: Vec<i64> = Vec::<i64>::new();
                plus(p.sum(), minus(q.y, q.x)) + m_in::calc(v) + crate::math::add(1, 2)
            }
        "#;

    let out = preprocess_source(src).expect("preprocess_source");
    assert_lexes_cleanly(&out);

    // Module-scoped items mangled
    assert!(out.contains("pub const math__SCALE"), "got:\n{}", out);
    assert!(out.contains("pub struct math__Point"), "got:\n{}", out);
    assert!(out.contains("impl math__Point"), "got:\n{}", out);
    // Method names inside `impl` stay unmangled
    assert!(out.contains("pub fn new(x: i64, y: i64) -> Self"), "got:\n{}", out);
    assert!(out.contains("pub fn sum(&self) -> i64"), "got:\n{}", out);
    // `pub(crate)` normalized to `pub`
    assert!(!out.contains("pub(crate)"), "got:\n{}", out);
    // Local variable `let helper = ...` NOT mangled to `math__helper`!
    assert!(out.contains("let helper = x + 1;"), "got:\n{}", out);
    // Qualified & imported calls rewritten cleanly
    assert!(out.contains("math__Point::new(3, 4)"), "got:\n{}", out);
    assert!(out.contains("math__Point {"), "got:\n{}", out);
    assert!(out.contains("math__Op::Add(10)"), "got:\n{}", out);
    assert!(out.contains("math__Op::Add(n) => n"), "got:\n{}", out);
    assert!(out.contains("math__Op::Zero => 0"), "got:\n{}", out);
    assert!(out.contains("math__add(p.sum(), math__sub(q.y, q.x))"), "got:\n{}", out);
    assert!(out.contains("math__inner__calc(v)"), "got:\n{}", out);
    assert!(out.contains("math__add(v, root_bias()) + math__SCALE"), "got:\n{}", out);
    // `use std::vec::Vec;` preserved prelude `Vec` and injected `struct Vec<T>`!
    assert!(out.contains("pub struct Vec<T>"), "got:\n{}", out);
    // No leftover `mod` or `use` statements
    assert!(!out.contains("use math"), "got:\n{}", out);
}

#[test]
fn test_builtin_macros_println_print_assert_dbg_vec_panic() {
    let src = r#"
            fn main() -> i64 {
                println!();
                println!("hello world");
                println!("x = {}, y = {:?}, braces = {{ok}}, s = {}", 42, 99, "yo");
                let k = 7;
                print!("k = {k}");
                assert!(k == 7);
                assert_eq!(k + 1, 8);
                assert_ne!(k, 0);
                let d = dbg!(k * 2);
                let empty = vec![];
                let nums = vec![10, 20, 30];
                let zeros = vec![0; 5];
                if k < 0 {
                    unreachable!();
                }
                if k < -1 {
                    todo!();
                }
                if k < -2 {
                    panic!("boom");
                }
                d + nums.len() + zeros.len() + empty.len()
            }
        "#;

    let out = preprocess_source(src).expect("preprocess builtin macros");
    assert_lexes_cleanly(&out);

    assert!(out.contains("__eris_write_nl();"), "got:\n{}", out);
    assert!(out.contains("let __s = \"hello world\";"), "got:\n{}", out);
    assert!(out.contains("__eris_write_str(__s.as_ptr(), __s.len());"), "got:\n{}", out);
    assert!(out.contains("let __s = \"x = \";"), "got:\n{}", out);
    assert!(out.contains("__eris_write_i64(42);"), "got:\n{}", out);
    assert!(out.contains("let __s = \", braces = {ok}, s = \";"), "got:\n{}", out);
    assert!(out.contains("let __s = \"yo\";"), "got:\n{}", out);
    assert!(out.contains("__eris_write_i64(k);"), "got:\n{}", out);
    assert!(out.contains("if !(k == 7)"), "got:\n{}", out);
    assert!(out.contains("if (k + 1) != (8)"), "got:\n{}", out);
    assert!(out.contains("if (k) == (0)"), "got:\n{}", out);
    assert!(out.contains("let __dbg = (k * 2);"), "got:\n{}", out);
    assert!(out.contains("__eris_print_i64(__dbg);"), "got:\n{}", out);
    assert!(out.contains("Vec::<i64>::new()"), "got:\n{}", out);
    assert!(out.contains("__v.push(10);"), "got:\n{}", out);
    assert!(out.contains("__v.push(30);"), "got:\n{}", out);
    assert!(out.contains("while __i < __n"), "got:\n{}", out);
    assert!(out.contains("__eris_trap(2)"), "got:\n{}", out);
    // `vec!` caused `Vec<T>` prelude to be lazily injected, while unused `Option`/`Result`/`Box` were NOT!
    assert!(out.contains("pub struct Vec<T>"), "expected Vec<T> prelude");
    assert!(!out.contains("pub enum Option<T>"), "unused Option should not be injected");
    assert!(!out.contains("pub enum Result<T, E>"), "unused Result should not be injected");
    assert!(!out.contains("pub struct Box<T>"), "unused Box should not be injected");
}

#[test]
fn test_macro_rules_patterns_repetitions_and_recursion() {
    let src = r#"
            macro_rules! double {
                ($x:expr) => { $x * 2 };
            }

            macro_rules! sum_all {
                () => { 0 };
                ($($e:expr),+ $(,)?) => { 0 $( + $e )+ };
            }

            macro_rules! sum_rec {
                ($x:expr) => { $x };
                ($x:expr, $($rest:expr),+) => { $x + sum_rec!($($rest),+) };
            }

            macro_rules! make_getter {
                ($fn_name:ident, $ret:ty, $val:literal) => {
                    fn $fn_name() -> $ret { $val }
                };
            }

            make_getter!(get_forty_two, i64, 42);

            fn main() -> i64 {
                let a = double!(1 + 2);
                let b = sum_all!();
                let c = sum_all!(10, 20, 30,);
                let d = sum_rec!(1, 2, 3, 4);
                a + b + c + d + get_forty_two()
            }
        "#;

    let out = preprocess_source(src).expect("preprocess macro_rules");
    assert_lexes_cleanly(&out);

    assert!(!out.contains("macro_rules"), "macro_rules def must be stripped:\n{}", out);
    assert!(out.contains("fn get_forty_two() -> i64"), "got:\n{}", out);
    // Precedence hygiene: `double!(1 + 2)` -> `(1 + 2) * 2`!
    assert!(out.contains("let a = (1 + 2) * 2;"), "got:\n{}", out);
    assert!(out.contains("let b = 0;"), "got:\n{}", out);
    assert!(out.contains("let c = 0 + 10 + 20 + 30;"), "got:\n{}", out);
    assert!(out.contains("let d = 1 + 2 + 3 + 4;"), "got:\n{}", out);
}

#[test]
fn test_attribute_stripping_and_raw_strings() {
    let src = r##"
            #![allow(unused_variables, dead_code)]
            #![cfg(all(unix, not(windows)))]

            #[derive(Clone, Copy, Debug, PartialEq)]
            #[allow(non_camel_case_types)]
            pub struct Pair {
                pub a: i64,
                pub b: i64,
            }

            #[inline(always)]
            fn main() -> i64 {
                println!(r#"#[not_an_attr] "quoted""#);
                let p = Pair { a: 3, b: 4 };
                p.a + p.b
            }
        "##;

    let out = preprocess_source(src).expect("preprocess attributes");
    assert_lexes_cleanly(&out);
    assert!(!out.contains("#![allow"), "got:\n{}", out);
    assert!(!out.contains("#[derive"), "got:\n{}", out);
    assert!(!out.contains("#[inline"), "got:\n{}", out);
    assert!(out.contains("pub struct Pair"), "got:\n{}", out);
    // Raw string content preserved safely as escaped Rust string!
    assert!(out.contains("#[not_an_attr] \\\"quoted\\\""), "got:\n{}", out);
}

#[test]
fn test_prelude_lazy_injection_and_no_clobber_user_defs() {
    // 1. Plain code with zero prelude references -> zero prelude injected!
    let plain = "fn main() -> i64 { 42 }";
    let plain_out = preprocess_source(plain).expect("plain");
    assert!(!plain_out.contains("enum Option"));
    assert!(!plain_out.contains("struct Vec"));
    assert!(!plain_out.contains("struct Box"));
    assert!(!plain_out.contains("enum Result"));

    // 2. User defines their own `struct Vec` and `enum Option` -> MUST NOT clobber!
    let custom = r#"
            struct Vec { custom_x: i64 }
            enum Option { Nothing, Just(i64) }
            fn main() -> i64 {
                let v = Vec { custom_x: 5 };
                let o = Option::Just(v.custom_x);
                match o {
                    Option::Just(n) => n,
                    Option::Nothing => 0,
                }
            }
        "#;
    let custom_out = preprocess_source(custom).expect("custom");
    assert!(!custom_out.contains("pub struct Vec<T>"), "clobbered user Vec:\n{}", custom_out);
    assert!(!custom_out.contains("pub enum Option<T>"), "clobbered user Option:\n{}", custom_out);
    assert!(custom_out.contains("custom_x"), "got:\n{}", custom_out);

    // 3. Bare `Some`/`None`/`Ok`/`Err` qualification + lazy injection!
    let bare = r#"
            fn maybe(flag: bool) -> Option<i64> {
                if flag { Some(42) } else { None }
            }
            fn check(ok: bool) -> Result<i64, i64> {
                if ok { Ok(7) } else { Err(1) }
            }
            fn main() -> i64 {
                let b = Box::<i64>::new(10);
                let v = vec![1, 2, 3];
                maybe(true).unwrap() + check(true).unwrap() + b.get() + v.len()
            }
        "#;
    let bare_out = preprocess_source(bare).expect("bare prelude");
    assert_lexes_cleanly(&bare_out);
    assert!(bare_out.contains("pub enum Option<T>"), "got:\n{}", bare_out);
    assert!(bare_out.contains("pub enum Result<T, E>"), "got:\n{}", bare_out);
    assert!(bare_out.contains("pub struct Vec<T>"), "got:\n{}", bare_out);
    assert!(bare_out.contains("pub struct Box<T>"), "got:\n{}", bare_out);
    assert!(bare_out.contains("Option::<i64>::Some(42)"), "got:\n{}", bare_out);
    assert!(bare_out.contains("Option::<i64>::None"), "got:\n{}", bare_out);
    assert!(bare_out.contains("Result::<i64, i64>::Ok(7)"), "got:\n{}", bare_out);
    assert!(bare_out.contains("Result::<i64, i64>::Err(1)"), "got:\n{}", bare_out);
}

#[test]
fn test_end_to_end_prelude_and_modules_track2_generic_compatibility() {
    let src = r#"
            mod geom {
                pub struct Wrap<T> { pub v: T }
                impl<T> Wrap<T> {
                    pub fn get(&self) -> T { self.v }
                }
            }

            use geom::Wrap;

            fn main() -> i64 {
                let w: Wrap<i64> = Wrap::<i64> { v: 11 };
                let opt: Option<i64> = Option::<i64>::Some(w.get());
                let res: Result<i64, i64> = Result::<i64, i64>::Ok(opt.unwrap());
                let b: Box<i64> = Box::<i64>::new(res.unwrap());
                let mut v: Vec<i64> = vec![1, 2, 3];
                v.push(b.get());
                v.get(3)
            }
        "#;

    let preprocessed = preprocess_source(src).expect("preprocess e2e");
    assert_lexes_cleanly(&preprocessed);

    // Verify exact token-stream compatibility with Track 2 (`generics.metal` Pass M1 & M2 rules):
    // - Balanced braces everywhere
    // - Top-level generic `struct`/`enum`/`impl` headers match `mono_mark_generics` pattern exactly
    // - All turbofish sites `Name::<Arg>` use concrete single-ident type args accepted by `mono_discover_and_mark_sites`
    let bytes = preprocessed.as_bytes();
    let (toks, _hi32, depth) = lex_rust_reference(bytes);
    assert!(!toks.is_empty());

    let mut brace_balance = 0i32;
    for t in &toks {
        if t.kind == TOK_LBRACE {
            brace_balance += 1;
        } else if t.kind == TOK_RBRACE {
            brace_balance -= 1;
        }
        assert!(brace_balance >= 0, "negative brace depth in preprocessed output");
    }
    assert_eq!(brace_balance, 0, "unbalanced braces in preprocessed output");

    // Count top-level generic definitions discovered by `generics.metal`'s exact `mono_mark_generics` predicate!
    let mut generic_defs: Vec<(u32, u32)> = Vec::new();
    for i in 0..toks.len() {
        if depth[i] != 0 {
            continue;
        }
        let k = toks[i].kind;
        if (k == TOK_KW_STRUCT || k == TOK_KW_ENUM)
            && i + 2 < toks.len()
            && toks[i + 1].kind == TOK_IDENT
            && toks[i + 2].kind == TOK_LT
        {
            generic_defs.push((k, toks[i + 1].data));
        } else if k == TOK_KW_IMPL && i + 1 < toks.len() && toks[i + 1].kind == TOK_LT {
            // Find target name after matching `>`
            let mut p = i + 2;
            while p < toks.len() && toks[p].kind != TOK_GT {
                p += 1;
            }
            if p + 1 < toks.len() && toks[p + 1].kind == TOK_IDENT {
                generic_defs.push((k, toks[p + 1].data));
            }
        }
    }

    // Expect 10 generic defs: (struct/enum + impl) x 5 (Option, Result, Vec, Box, geom__Wrap)!
    assert_eq!(generic_defs.len(), 10, "expected 10 generic defs (5 types + 5 impls), got {}", generic_defs.len());
    for (expected_kind, expected_name) in [
        (TOK_KW_ENUM, "Option"),
        (TOK_KW_IMPL, "Option"),
        (TOK_KW_ENUM, "Result"),
        (TOK_KW_IMPL, "Result"),
        (TOK_KW_STRUCT, "Vec"),
        (TOK_KW_IMPL, "Vec"),
        (TOK_KW_STRUCT, "Box"),
        (TOK_KW_IMPL, "Box"),
        (TOK_KW_STRUCT, "geom__Wrap"),
        (TOK_KW_IMPL, "geom__Wrap"),
    ] {
        let h = fnv1a_32(expected_name.as_bytes());
        assert!(
            generic_defs.contains(&(expected_kind, h)),
            "missing generic def ({}, '{}') in {:?}",
            expected_kind,
            expected_name,
            generic_defs
        );
    }

    // Verify deterministic mangling hashes match Track 2 conventions
    assert_eq!(mangle_name("geom__Wrap", &["i64"]).1, "geom__Wrap__i64");
    assert_eq!(mangle_name("Vec", &["i64"]).1, "Vec__i64");
    assert_eq!(mangle_name("Option", &["i64"]).1, "Option__i64");
    assert_eq!(mangle_name("Result", &["i64", "i64"]).1, "Result__i64__i64");
    assert_eq!(mangle_name("Box", &["i64"]).1, "Box__i64");
}

#[test]
fn test_glob_imports_enum_variant_imports_concrete_prelude_and_edge_cases() {
    // 1. Glob import `use ops::*;`, enum variant import `use ops::Kind::High;`, and `OptionI64`/`VecI64`
    let src = r#"
            mod ops {
                pub const K: i64 = 3;
                pub enum Kind { Low, High }
                pub fn triple(x: i64) -> i64 { x * K }
            }

            use ops::*;
            use ops::Kind::High;

            macro_rules! set_field {
                ($lhs:expr, $rhs:expr) => { $lhs = $rhs; };
            }

            macro_rules! run_block {
                ($b:block) => { $b };
            }

            fn main() -> i64 {
                let mut v = VecI64::new();
                v.push(triple(K));
                let mut x = 0;
                set_field!(x, v.get(0));
                let k = High;
                let bonus = match k {
                    High => 10,
                    Kind::Low => 0,
                };
                let o = OptionI64::Some(bonus);
                run_block!({ x + o.unwrap() })
            }
        "#;

    let out = preprocess_source(src).expect("preprocess edge cases");
    assert_lexes_cleanly(&out);
    assert!(out.contains("pub enum OptionI64"), "got:\n{}", out);
    assert!(out.contains("pub struct VecI64"), "got:\n{}", out);
    assert!(out.contains("ops__triple(ops__K)"), "got:\n{}", out);
    assert!(out.contains("x = v.get(0);"), "LHS expr must not be parenthesized:\n{}", out);
    assert!(out.contains("let k = ops__Kind::High;"), "got:\n{}", out);
    assert!(out.contains("ops__Kind::High => 10"), "got:\n{}", out);
    assert!(out.contains("ops__Kind::Low => 0"), "got:\n{}", out);

    // 2. Format-string & unknown-macro error handling
    assert!(preprocess_source("fn f() { println!(\"bad } brace\"); }").is_err());
    assert!(preprocess_source("fn f() { println!(\"{} {}\", 1); }").is_err());
    assert!(preprocess_source("fn f() { no_such_macro!(1); }").is_err());

    // 3. Cyclic multi-file `mod` detection + self-recursive macro recursion limit
    let dir = test_crate_dir("cycle_detect");
    let a_rs = dir.join("a.rs");
    write_src(&a_rs, "mod loop_self;\n");
    let loop_link = dir.join("loop_self.rs");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&a_rs, &loop_link).expect("create cycle symlink");
        let cyc_err = load_crate_from_file(&a_rs).expect_err("expected cyclic mod error");
        assert!(cyc_err.contains("cyclic module"), "unexpected cyc_err: {}", cyc_err);
    }

    let inf_mac = r#"
            macro_rules! inf {
                ($x:expr) => { inf!($x) };
            }
            fn main() -> i64 { inf!(1) }
        "#;
    let err = preprocess_source(inf_mac).expect_err("expected recursion limit error");
    assert!(err.contains("recursion limit"), "unexpected err: {}", err);
}

#[test]
fn test_macros_inside_modules_nested_use_trees_and_shadowing() {
    let src = r#"
            mod alpha {
                macro_rules! def_binop {
                    ($name:ident, $op:tt) => {
                        pub fn $name(a: i64, b: i64) -> i64 { a $op b }
                    };
                }
                def_binop!(plus, +);
                def_binop!(times, *);

                pub fn val() -> i64 { 10 }

                pub mod beta {
                    pub fn val() -> i64 { super::val() + 5 }
                    pub fn quad(x: i64) -> i64 { self::val() + super::times(x, 4) }
                }
            }

            macro_rules! my_log {
                ($($t:tt)*) => { println!($($t)*) };
            }

            use alpha::{self as a_mod, plus, beta::{val as beta_val, quad}};

            fn main() -> i64 {
                let alpha = 2;
                my_log!("alpha = {}", alpha);
                assert_eq!(plus(alpha, a_mod::val()), 12);
                let _nested: Box<Option<i64>> = Box::<Option<i64>>::new(Option::<i64>::Some(beta_val()));
                quad(alpha)
            }
        "#;

    let out = preprocess_source(src).expect("preprocess complex integration");
    assert_lexes_cleanly(&out);

    assert!(out.contains("pub fn alpha__plus(a: i64, b: i64) -> i64"), "got:\n{}", out);
    assert!(out.contains("pub fn alpha__times(a: i64, b: i64) -> i64"), "got:\n{}", out);
    assert!(out.contains("pub fn alpha__beta__val() -> i64"), "got:\n{}", out);
    assert!(out.contains("alpha__val() + 5"), "super::val() inside alpha::beta must resolve to alpha__val:\n{}", out);
    assert!(out.contains("alpha__beta__val() + alpha__times(x, 4)"), "got:\n{}", out);
    // Local `let alpha = 2;` preserved while `a_mod::val()` resolves to `alpha__val()`!
    assert!(out.contains("let alpha = 2;"), "got:\n{}", out);
    assert!(out.contains("if (alpha__plus(alpha, alpha__val())) != (12)"), "got:\n{}", out);
    assert!(out.contains("Box<Option<i64>>"), "got:\n{}", out);
    assert!(out.contains("alpha__beta__quad(alpha)"), "got:\n{}", out);
}

#[test]
fn test_gpu_module_remapper_cpu_reference_and_agx_safety() {
    // 1. Verify `#[repr(C)]` struct layouts
    assert_eq!(std::mem::size_of::<ModRemapRule>(), 32);
    assert_eq!(std::mem::align_of::<ModRemapRule>(), 4);
    assert_eq!(std::mem::size_of::<ModRemapParams>(), 16);
    assert_eq!(std::mem::align_of::<ModRemapParams>(), 4);

    // 2. Verify CPU reference parity for multi-segment paths, `self::`, scoped shadowing, and `.` / `:` guards!
    let src = "fn f(p: Point) -> i64 { let y = alias(1); let x = a::b::calc(p.calc) + self::helper(1) + alias(2); S { alias: x }.alias }";
    let (toks, hi32, _) = lex_rust_reference(src.as_bytes());
    let alias_hash = fnv1a_32(b"alias");
    let alias_positions: Vec<u32> = toks
        .iter()
        .enumerate()
        .filter_map(|(i, t)| (t.kind == TOK_IDENT && t.data == alias_hash).then_some(i as u32))
        .collect();
    assert_eq!(alias_positions.len(), 4); // alias(1), alias(2), alias:, .alias
    let second_alias = alias_positions[1];

    let rules = vec![
        make_remap_rule(&["a", "b", "calc"], "a__b__calc", 0, toks.len() as u32),
        make_remap_rule(&["self", "helper"], "cur__helper", 0, toks.len() as u32),
        make_remap_rule(&["alias"], "outer__alias", 0, toks.len() as u32),
        // Narrower scope covers ONLY the second `alias(2)` call!
        make_remap_rule(&["alias"], "inner__alias", second_alias, second_alias + 1),
    ];

    let (out_toks, _out_hi, remapped) = remap_tokens_cpu(&toks, &hi32, &rules);
    assert_eq!(
        remapped, 4,
        "expected a::b::calc, self::helper, alias(1), and alias(2) to remap (NOT alias: or .alias)"
    );
    assert!(out_toks.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"a__b__calc")));
    assert!(out_toks.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"cur__helper")));
    assert!(out_toks.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"outer__alias")));
    assert!(out_toks.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"inner__alias")));
    // Guarded `.alias` and `alias:` must preserve original `alias` hash!
    let preserved_alias = out_toks.iter().filter(|t| t.kind == TOK_IDENT && t.data == alias_hash).count();
    assert_eq!(preserved_alias, 2);

    // 3. Verify `SHADER_MODULES` kernel exports & Apple M5 AGX safety invariants!
    let code_only: String =
        SHADER_MODULES.lines().map(|line| line.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");
    for &k in MODULES_KERNELS {
        let needle = format!("kernel void {}(", k);
        assert!(code_only.contains(&needle), "MODULES_KERNELS entry '{}' missing from modules.metal", k);
    }
    assert!(!code_only.contains("nullptr"), "AGX violation: nullptr found in modules.metal");
    assert!(!code_only.contains("switch"), "Avoid switch statements in modules.metal");
    assert!(!code_only.contains("uchar"), "No uchar in modules.metal");
    assert!(!code_only.contains("for (int "), "All loops must be forward uint loops");
    assert!(
        !code_only.contains("k--") && !code_only.contains("i--") && !code_only.contains("p--"),
        "AGX violation: backwards-decrementing loop variable found in modules.metal"
    );
}

#[test]
fn test_m9_string_prelude_static_copy_hashes_and_let_turbofish() {
    // 1. Lazy String prelude + `use std::string::String;` + `static` + `let mut v: Vec<i64> = Vec::with_capacity(8);`
    let src = r#"
            use std::string::String;
            mod geo {
                #[derive(Copy, Clone)]
                pub struct Pt { pub x: i64, pub y: i64 }
            }
            static TAG: &'static str = "hi";
            fn main() {
                let s = String::from(TAG);
                let mut v: Vec<i64> = Vec::with_capacity(8);
                v.push(s.len() as i64);
            }
        "#;
    let (out, copy_hashes) = preprocess_source_with_meta(src).expect("preprocess M9");
    assert!(out.contains("pub struct String"), "String prelude should be injected:\n{}", out);
    assert!(out.contains("pub struct Vec<T>"), "Vec prelude should be injected:\n{}", out);
    assert!(
        out.contains("Vec::<i64>::with_capacity"),
        "let-annotated Vec::with_capacity should infer turbofish:\n{}",
        out
    );
    assert!(out.contains("static TAG"), "static item should be preserved:\n{}", out);
    assert!(copy_hashes.contains(&fnv1a_32(b"Pt")));
    assert!(copy_hashes.contains(&fnv1a_32(b"geo__Pt")));
    assert_lexes_cleanly(&out);

    // 2. No-clobber when user defines own `struct String`
    let custom = r#"
            struct String { len: i64 }
            fn main() -> i64 { let s = String { len: 3 }; s.len }
        "#;
    let out_custom = preprocess_source(custom).expect("preprocess custom String");
    assert!(!out_custom.contains("pub fn push_str"), "user-defined String must not be clobbered:\n{}", out_custom);
}

#[test]
fn test_m14_derive_default_and_byte_raw_strings() {
    let src = r##"
            #[derive(Default, Copy, Clone)]
            struct Unit;
            #[derive(Default, Copy, Clone)]
            struct Pair(i64, bool);
            #[derive(Default)]
            struct Config {
                pub count: usize,
                pub ratio: f64,
                pub label: &'static str,
                pub tag: [u8; 4],
                pub pair: Pair,
                pub items: Vec<i64>,
                pub opt: Option<i64>,
            }
            #[derive(Default)]
            struct Generic<T> { val: T }
            fn main() {
                let b1 = b"hello\x00";
                let b2 = br#"raw "quoted" \n bytes"#;
                let _ = (Unit::default(), Pair::default(), Config::default(), b1, b2);
            }
        "##;
    let out = preprocess_source(src).expect("preprocess M14");
    assert!(out.contains("impl Unit"), "expected Unit Default impl:\n{}", out);
    assert!(out.contains("impl Pair"), "expected Pair Default impl:\n{}", out);
    assert!(out.contains("impl Config"), "expected Config Default impl:\n{}", out);
    assert!(out.contains("Vec::<i64>::default()"), "expected generic Vec field default:\n{}", out);
    assert!(out.contains("Option::<i64>::default()"), "expected generic Option field default:\n{}", out);
    assert!(!out.contains("impl Generic"), "generic struct must be skipped cleanly:\n{}", out);
    assert!(out.contains("b\"raw \\\"quoted\\\" \\\\n bytes\""), "raw byte string must normalize:\n{}", out);
    assert_lexes_cleanly(&out);
}

#[test]
fn test_m22_functional_iterator_chains_desugar() {
    let src = r#"
            fn demo(nums: &[i64], text: &str, a: i64, b: i64) -> i64 {
                let s1 = nums.iter().filter(|&&x| x > 0).map(|&x| x * 2).sum::<i64>();
                let c1 = text.split_whitespace().count();
                let m1 = a.min(b);
                let f1 = text.find("hi");
                let has_big = nums.iter().any(|&x| x > 10);
                let v: Vec<i64> = nums.iter().copied().skip(1).take(3).collect();
                let mut acc = 0i64;
                for x in (0i64..20).step_by(3).skip(1).take(4) {
                    acc += x;
                }
                if has_big { s1 + c1 as i64 + m1 + v.len() as i64 + acc } else { f1.unwrap_or(0) as i64 }
            }
        "#;
    let out = preprocess_source(src).expect("preprocess M22 iter chains");
    assert!(out.contains("for __it_"), "expected desugared native for loops:\n{}", out);
    assert!(out.contains("a.min(b)"), "non-iterator a.min(b) must remain untouched:\n{}", out);
    assert!(out.contains("text.find(\"hi\")"), "non-iterator str::find must remain untouched:\n{}", out);
    assert!(out.contains("pub struct Vec<T>"), "collect() should trigger Vec prelude injection:\n{}", out);
    assert!(out.contains("pub enum Option<T>"), "Option prelude should be injected:\n{}", out);
    assert_lexes_cleanly(&out);
}

#[test]
fn test_m23_combinators_and_generic_fn_inference() {
    let src = r#"
            fn id<T>(x: T) -> T { x }
            fn first_of<T: Copy>(xs: &[T]) -> T { xs[0] }
            fn demo(o: Option<i64>, s: &str) -> i64 {
                let a = id(42i64);
                let arr: [f64; 2] = [1.5, 2.5];
                let f = first_of(&arr);
                let b = o.map(|x| x * 2).filter(|&x| x > 10).unwrap_or_else(|| 7);
                let c = s.parse::<f64>().map(|v| v + f).unwrap_or(0.0);
                a + b + (c as i64)
            }
        "#;
    let out = preprocess_source(src).expect("preprocess M23");
    assert!(out.contains("id::<i64>"), "expected inferred generic call id::<i64>:\n{}", out);
    assert!(out.contains("first_of::<f64>"), "expected inferred slice generic first_of::<f64>:\n{}", out);
    assert!(out.contains("__eris_parse_f64"), "expected f64 parse rewrite:\n{}", out);
    assert!(out.contains("__eris_parse_f64_str"), "expected PRELUDE_FLOAT_PARSE injected:\n{}", out);
    assert_lexes_cleanly(&out);
}

#[test]
fn test_m24_zip_and_chain_desugar() {
    let src = r#"
            fn demo(a: &[i64], b: &[i64], s: &str) -> i64 {
                let dot = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum::<i64>();
                let ch = a.iter().chain(b.iter()).copied().take(4).sum::<i64>();
                let mut acc = 0i64;
                for (c1, c2) in s.chars().zip("abc".chars()) {
                    if c1 == c2 { acc += 1; }
                }
                dot + ch + acc
            }
        "#;
    let out = preprocess_source(src).expect("preprocess M24 zip+chain");
    assert!(out.contains("__it_zi_"), "expected zip index loop:\n{}", out);
    assert!(out.contains("'__it_ch_"), "expected labeled chain loop:\n{}", out);
    assert!(out.contains("__it_zcp_"), "expected UTF-8 chars zip decoder:\n{}", out);
    assert_lexes_cleanly(&out);
}

#[test]
fn test_m25_btree_flatmap_retain_str_desugar() {
    let src = r#"
            use std::collections::{BTreeMap, BTreeSet};
            fn demo(s: &str) -> i64 {
                let mut m: BTreeMap<i64, i64> = BTreeMap::new();
                m.insert(2, 20);
                m.insert(1, 10);
                let mut set: BTreeSet<i64> = BTreeSet::new();
                set.insert(3);
                let mut v: Vec<i64> = vec![1, 2, 3, 4];
                v.retain(|&x| x % 2 == 0);
                let fm: i64 = (1i64..=3).flat_map(|n| 1i64..=n).sum::<i64>();
                let lo = s.to_lowercase();
                let sp = s.split_once('=').is_some();
                let ks: i64 = m.keys().copied().sum::<i64>() + set.iter().copied().sum::<i64>();
                if sp { fm + ks + (lo.len() as i64) + (v.len() as i64) } else { 0 }
            }
        "#;
    let out = preprocess_source(src).expect("preprocess M25");
    assert!(out.contains("pub struct BTreeMap<"), "expected BTreeMap prelude:\n{}", out);
    assert!(out.contains("pub struct BTreeSet<"), "expected BTreeSet prelude:\n{}", out);
    assert!(out.contains("__eris_str_to_lowercase"), "expected str case prelude:\n{}", out);
    assert!(out.contains("__eris_str_split_once"), "expected split_once prelude:\n{}", out);
    assert!(out.contains("__ret_w_"), "expected Vec::retain compaction:\n{}", out);
    assert!(out.contains("__eris_key_opt_at"), "expected BTreeMap::keys() lowering:\n{}", out);
    assert!(out.contains("__eris_ref_at"), "expected BTreeSet::iter() lowering:\n{}", out);
    assert_lexes_cleanly(&out);
}

#[test]
fn test_m26_as_ref_vec_macro_and_tuple_for_desugar() {
    let src = r#"
            struct Pt { x: i64, y: i64 }
            fn demo(pairs: &[(i64, i64)], o: Option<String>) -> i64 {
                let pts = vec![Pt { x: 1, y: 2 }, Pt { x: 3, y: 4 }];
                let len = o.as_ref().map(|s| s.len() as i64).unwrap_or(0);
                let mut sum: i64 = 0;
                for &(a, b) in pairs {
                    sum += a + b;
                }
                sum + len + (pts.len() as i64)
            }
        "#;
    let out = preprocess_source(src).expect("preprocess M26");
    assert!(out.contains("Vec::<Pt>::new()"), "expected inferred Vec::<Pt>:\n{}", out);
    assert!(out.contains("__eris_enum_as_ref"), "expected Option::as_ref lowering:\n{}", out);
    assert!(out.contains("for &__ft_"), "expected tuple-for desugaring:\n{}", out);
    assert_lexes_cleanly(&out);
}

#[test]
fn test_m28_char_strings_and_combinators_desugar() {
    let src = r#"
            fn demo(xs: &[i64], ys: &[i64]) -> i64 {
                let mut s = String::from("a1-b2");
                s.retain(|c| c.is_alphanumeric());
                let (sum, cnt): (i64, usize) = xs.iter().fold((0, 0), |(a, b), &x| (a + x, b + 1));
                let r = xs.iter().copied().reduce(|a, b| a + b).unwrap_or(0);
                let (ev, od): (Vec<i64>, Vec<i64>) = xs.iter().copied().partition(|&x| x % 2 == 0);
                let (za, zb): (Vec<i64>, Vec<i64>) = xs.iter().copied().zip(ys.iter().copied()).unzip();
                sum + (cnt as i64) + r + (ev.len() as i64) + (od.len() as i64) + (za.len() as i64) + (zb.len() as i64) + (s.len() as i64)
            }
        "#;
    let out = preprocess_source(src).expect("preprocess M28");
    assert!(out.contains("impl char"), "expected lazy char_ext prelude:\n{}", out);
    assert!(out.contains("__ret_s_"), "expected String::retain char filter:\n{}", out);
    assert!(out.contains("__it_nx_"), "expected tuple-SROA fold registers:\n{}", out);
    assert!(out.contains("__it_has_"), "expected scalar reduce lowering:\n{}", out);
    assert!(out.contains("__it_pt_"), "expected partition lowering:\n{}", out);
    assert!(out.contains("__it_ua_"), "expected unzip lowering:\n{}", out);
    assert_lexes_cleanly(&out);
}

#[test]
fn test_m30_entry_iter_str_desugar() {
    let src = r#"
            use std::collections::HashMap;
            fn demo(s: &str, xs: &[i64]) -> i64 {
                let mut m: HashMap<i64, i64> = HashMap::new();
                *m.entry(1).and_modify(|v| *v += 1).or_insert(0) += 1;
                let a: i64 = xs.iter().copied().skip_while(|&x| x < 2).take_while(|&x| x < 10).sum();
                let b: i64 = xs.iter().copied().scan(0i64, |st, x| { *st += x; Some(*st) }).sum();
                let c = s.trim_matches('/').rsplit(',').count() as i64;
                let mut d: i64 = 0;
                for (i, _) in s.char_indices() { d += i as i64; }
                a + b + c + d
            }
        "#;
    let out = preprocess_source(src).expect("preprocess M30");
    assert!(out.contains("__eris_entry_insert_mut"), "expected entry lowering:\n{}", out);
    assert!(out.contains("__it_swd_"), "expected skip_while lowering:\n{}", out);
    assert!(out.contains("__it_tw_"), "expected take_while lowering:\n{}", out);
    assert!(out.contains("__it_sc_"), "expected scan lowering:\n{}", out);
    assert!(out.contains("__it_cis_"), "expected char_indices lowering:\n{}", out);
    assert!(out.contains("rsplit_once"), "expected rsplit lowering:\n{}", out);
    assert!(out.contains("__tm_lo_"), "expected trim_matches lowering:\n{}", out);
    assert_lexes_cleanly(&out);
}

#[test]
fn test_m32_ordering_sort_by_option_mut_and_iter_desugar() {
    let src = r#"
        use std::cmp::Ordering;
        fn demo(s: &str, xs: &mut [i64]) -> i64 {
            let mut o: Option<i64> = Some(3);
            let a = o.take().unwrap_or(0);
            *o.get_or_insert(4) += 1;
            xs.sort_by(|x, y| y.cmp(x).then_with(|| Ordering::Equal));
            let p = xs.iter().rposition(|&x| x == 1).unwrap_or(0) as i64;
            let k = s.splitn(2, ',').count() as i64;
            a + o.unwrap_or(0) + p + k
        }
    "#;
    let out = preprocess_source(src).expect("preprocess M32");
    assert!(out.contains("enum Ordering"), "expected lazy Ordering prelude:\n{}", out);
    assert!(out.contains("__sb_w_"), "expected stable sort_by lowering:\n{}", out);
    assert!(out.contains("__eris_enum_as_ref(&mut"), "expected get_or_insert lowering:\n{}", out);
    assert!(out.contains("split_once"), "expected splitn lowering:\n{}", out);
    assert_lexes_cleanly(&out);
}
