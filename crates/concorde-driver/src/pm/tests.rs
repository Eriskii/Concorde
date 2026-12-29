use super::abi::{parse_bridge_api_methods, render_bridge_abi, wire_to_canon};
use super::*;

fn pm_manifest(name: &str) -> Manifest {
    Manifest { name: name.into(), crate_type: "proc-macro".into(), ..Default::default() }
}

#[test]
fn used_allows_layered_served_proc_macros_and_rejects_cycles() {
    let g = Graph {
        libs: vec![pm_manifest("bevy_extract_macros"), pm_manifest("bevy_render_macros")],
        deps: vec![vec![], vec![("bevy_extract_macros".into(), 0)]],
        paths: vec![PathBuf::from("extract.rlib"), PathBuf::from("render.rlib")],
        user: vec![(alias(0), 0), (alias(1), 1)],
    };
    assert_eq!(used(&g, true).unwrap(), vec![0]);

    let cyc = Graph {
        libs: vec![pm_manifest("a"), pm_manifest("b")],
        deps: vec![vec![("b".into(), 1)], vec![("a".into(), 0)]],
        paths: vec![PathBuf::from("a.rlib"), PathBuf::from("b.rlib")],
        user: vec![(alias(0), 0), (alias(1), 1)],
    };
    assert!(used(&cyc, true).unwrap_err().contains("cyclic proc-macro dependency"));
}

#[test]
fn configure_standalone_host_enables_o2_and_honors_debug_override() {
    let mut host = Cfg {
        pm_host: true,
        overflow_checks: true,
        debug_assertions: true,
        ub_checks: true,
        opt_mode: concorde_lower::opt_mode::DEFAULT,
        optimize: false,
        ..Default::default()
    };
    configure_standalone_host(&mut host, true);
    assert_eq!(host.opt_mode, concorde_lower::opt_mode::DEFAULT);
    assert!(host.overflow_checks);
    assert!(host.debug_assertions);
    assert!(!host.optimize);

    configure_standalone_host(&mut host, false);
    assert_eq!(host.opt_mode, concorde_lower::opt_mode::O2);
    assert!(host.optimize);
    assert!(!host.overflow_checks);
    assert!(!host.debug_assertions);
    assert!(!host.ub_checks);

    let mut light = Cfg { pm_host: true, overflow_checks: true, ..Default::default() };
    configure_host_opt(&mut light, false, false);
    assert_eq!(light.opt_mode, concorde_lower::opt_mode::O1);
    assert!(light.optimize);
    assert!(!light.overflow_checks);

    let g = Graph {
        libs: vec![
            pm_manifest("zerocopy_derive"),
            pm_manifest("logos_derive"),
            pm_manifest("a"),
            pm_manifest("b"),
            pm_manifest("c"),
        ],
        deps: vec![vec![]; 5],
        paths: vec![PathBuf::new(); 5],
        user: vec![],
    };
    assert!(!needs_o2_host(&g, &[0]));
    assert!(needs_o2_host(&g, &[1]));
    assert!(needs_o2_host(&g, &[0, 2, 3, 4]));
}

#[test]
fn pm_server_lex_literal_and_stream_fast_path() {
    use super::tokens::{ALONE, BRACE, BRACKET, JOINT, JOINT_HIDDEN, PAREN, Sp, Tok, Tree, lit};

    assert!(SERVER.iter().any(|(path, _)| *path == "server/lex.rs"));
    assert!(lex::is_ascii_ident("foo_1"));
    assert!(!lex::is_ascii_ident("") && !lex::is_ascii_ident("1a") && !lex::is_ascii_ident("a-b"));

    for (input, want) in [
        ("0", (lit::INTEGER, 0, "0", None)),
        (" -42 ", (lit::INTEGER, 0, "-42", None)),
        ("1_000_u64", (lit::INTEGER, 0, "1_000_", Some("u64"))),
        ("0xff", (lit::INTEGER, 0, "0xff", None)),
        ("0xff_u32", (lit::INTEGER, 0, "0xff_", Some("u32"))),
        ("0b1010_u8", (lit::INTEGER, 0, "0b1010_", Some("u8"))),
        ("0o755", (lit::INTEGER, 0, "0o755", None)),
        ("3.14", (lit::FLOAT, 0, "3.14", None)),
        ("-3.14f64", (lit::FLOAT, 0, "-3.14", Some("f64"))),
        ("\"hello world\"", (lit::STR, 0, "hello world", None)),
        ("\"a\\nb\\r\\t\\\\\\\"\\'\\0\\x7f\"", (lit::STR, 0, "a\\nb\\r\\t\\\\\\\"\\'\\0\\x7f", None)),
        ("b\"abc\"", (lit::BYTE_STR, 0, "abc", None)),
        ("b\"a\\n\\x00\\xff\"", (lit::BYTE_STR, 0, "a\\n\\x00\\xff", None)),
        ("'x'", (lit::CHAR, 0, "x", None)),
        ("'\\n'", (lit::CHAR, 0, "\\n", None)),
        ("'\\''", (lit::CHAR, 0, "\\'", None)),
        ("'\\x7f'", (lit::CHAR, 0, "\\x7f", None)),
        ("b'Z'", (lit::BYTE, 0, "Z", None)),
        ("b'\\x00'", (lit::BYTE, 0, "\\x00", None)),
        ("b'\\xff'", (lit::BYTE, 0, "\\xff", None)),
    ] {
        assert_eq!(lex::lex_literal(input), Some(want), "input={input:?}");
    }

    for fallback in [
        "", "   ", "- 42", "0x", "0x_u32", "0X10", "0b2", "0b1e2", "0o8", "1.", "1e5", "3.14e-2", "\"a\rb\"",
        "\"\\x80\"", "\"\\xff\"", "\"\\u{41}\"", "\"\\a\"", "\"a\\\nb\"", "\"hi\"suf", "r\"raw\"", "r#\"raw\"#",
        "br\"raw\"", "c\"cstr\"", "'\\x80'", "'\\xff'", "'\\u{41}'", "'\\a'", "b'\\u{41}'", "b'\\a'",
        "\"caf\u{00e9}\"", "1 + 2", "foo",
    ] {
        assert_eq!(lex::lex_literal(fallback), None, "expected literal fallback for {fallback:?}");
    }

    let sp = Sp { lo: 1, hi: 2, ctx: 3, file: 4 };
    assert!(lex::lex_stream("", sp).unwrap().is_empty());
    assert!(lex::lex_stream("  \t\n  // plain comment\n", sp).unwrap().is_empty());
    assert!(lex::lex_stream("/* outer /* nested */ comment */", sp).unwrap().is_empty());

    let path = lex::lex_stream("std::vec::Vec<'a, u32>", sp).unwrap();
    assert_eq!(path.len(), 10);
    assert!(matches!(path[0], Tree::Token(Tok::Ident { sym, raw: false }, JOINT, _) if sym.as_str() == "std"));
    assert!(matches!(path[1], Tree::Token(Tok::Op(op), JOINT_HIDDEN, _) if op.as_str() == "::"));
    assert!(matches!(path[2], Tree::Token(Tok::Ident { sym, raw: false }, JOINT, _) if sym.as_str() == "vec"));
    assert!(matches!(path[3], Tree::Token(Tok::Op(op), JOINT_HIDDEN, _) if op.as_str() == "::"));
    assert!(matches!(path[4], Tree::Token(Tok::Ident { sym, raw: false }, JOINT, _) if sym.as_str() == "Vec"));
    assert!(matches!(path[5], Tree::Token(Tok::Op(op), JOINT_HIDDEN, _) if op.as_str() == "<"));
    assert!(matches!(path[6], Tree::Token(Tok::Lifetime { name, raw: false }, JOINT, _) if name.as_str() == "a"));
    assert!(matches!(path[7], Tree::Token(Tok::Op(op), ALONE, _) if op.as_str() == ","));
    assert!(matches!(path[8], Tree::Token(Tok::Ident { sym, raw: false }, JOINT, _) if sym.as_str() == "u32"));
    assert!(matches!(path[9], Tree::Token(Tok::Op(op), ALONE, _) if op.as_str() == ">"));

    let expr = lex::lex_stream("fn f(x: [u8; 4]) -> bool { x[0..=2]; 0.foo(); 0.0.bar(); a>>=1 }", sp).unwrap();
    assert!(expr.iter().any(|t| matches!(t, Tree::Group { delim, .. } if *delim == PAREN)));
    assert!(expr.iter().any(|t| matches!(t, Tree::Token(Tok::Op(op), _, _) if op.as_str() == "->")));
    let Some(Tree::Group { delim: d_brace, open_spacing, close_spacing, stream: body, .. }) = expr.last() else {
        panic!("expected trailing brace group");
    };
    assert_eq!(*d_brace, BRACE);
    assert_eq!(*open_spacing, ALONE);
    assert_eq!(*close_spacing, ALONE);
    assert!(body.iter().any(|t| matches!(t, Tree::Group { delim, .. } if *delim == BRACKET)));
    assert!(body.iter().any(|t| matches!(t, Tree::Token(Tok::Op(op), _, _) if op.as_str() == ">>=")));

    let attr = lex::lex_stream(
        "#![allow(unused)] r#type /* a /* b */ c */ \"a\\n\\x7f\" b\"\\xff\" '\\n' b'\\xff' 0xff_u16",
        sp,
    )
    .unwrap();
    assert_eq!(attr.len(), 9);
    assert!(matches!(attr[0], Tree::Token(Tok::Op(op), JOINT, _) if op.as_str() == "#"));
    assert!(matches!(attr[1], Tree::Token(Tok::Op(op), JOINT_HIDDEN, _) if op.as_str() == "!"));
    assert!(matches!(attr[2], Tree::Group { delim, .. } if delim == BRACKET));
    assert!(matches!(attr[3], Tree::Token(Tok::Ident { sym, raw: true }, ALONE, _) if sym.as_str() == "type"));
    assert!(matches!(attr[4], Tree::Token(Tok::Lit { kind: lit::STR, sym, .. }, ALONE, _) if sym.as_str() == "a\\n\\x7f"));
    assert!(matches!(attr[5], Tree::Token(Tok::Lit { kind: lit::BYTE_STR, sym, .. }, ALONE, _) if sym.as_str() == "\\xff"));
    assert!(matches!(attr[6], Tree::Token(Tok::Lit { kind: lit::CHAR, sym, .. }, ALONE, _) if sym.as_str() == "\\n"));
    assert!(matches!(attr[7], Tree::Token(Tok::Lit { kind: lit::BYTE, sym, .. }, ALONE, _) if sym.as_str() == "\\xff"));
    assert!(matches!(attr[8], Tree::Token(Tok::Lit { kind: lit::INTEGER, sym, suffix: Some(suf), .. }, ALONE, _) if sym.as_str() == "0xff_" && suf.as_str() == "u16"));

    let cm = lex::lex_stream("a/* mid */b", sp).unwrap();
    assert_eq!(cm.len(), 2);
    assert!(matches!(cm[0], Tree::Token(Tok::Ident { sym, raw: false }, ALONE, _) if sym.as_str() == "a"));
    assert!(matches!(cm[1], Tree::Token(Tok::Ident { sym, raw: false }, ALONE, _) if sym.as_str() == "b"));

    for fallback in [
        "/// outer doc\nfn f() {}", "//! inner doc\nfn f() {}", "/** outer block doc */ fn f() {}",
        "/*! inner block doc */ fn f() {}", "/**/ fn f() {}", "/* unterminated", "/*/", "r#self", "r#super",
        "r#crate", "r#Self", "r#_", "r\"raw\"", "r#\"raw\"#", "br\"raw\"", "c\"cstr\"", "cr#\"raw\"#", "k#gen",
        "\"\\x80\"", "\"\\u{41}\"", "'\\x80'", "'\\u{41}'", "'a'suf", "'ab'", "'r#a", "1e5", "1.", "0x", "0b2",
        "0o8", "(]", "(", ")", "#!/usr/bin/env rust\nfn main() {}", "\"caf\u{00e9}\"", "##", "#\"hi\"",
        "`tick`", "\\",
    ] {
        assert!(lex::lex_stream(fallback, sp).is_none(), "expected stream fallback for {fallback:?}");
    }

    assert_eq!(print::to_string(&[]), "");
    let single = lex::lex_stream("r#match", sp).unwrap();
    assert_eq!(print::to_string(&single), "r#match");
    let simple = lex::lex_stream("println!(\"a\\nb\", x.foo, #[allow(dead_code)] r#type)", sp).unwrap();
    assert_eq!(print::to_string(&simple), "println!(\"a\\nb\", x.foo, #[allow(dead_code)] r#type)");
    let if_not = lex::lex_stream("if !flag { return 0xff_u32; }", sp).unwrap();
    assert_eq!(print::to_string(&if_not), "if !flag { return 0xff_u32; }");
    let long = lex::lex_stream(
        "fn alpha() { let first_long_identifier = 123456; let second_long_identifier = 789012; let third_long_identifier = first_long_identifier + second_long_identifier; }",
        sp,
    )
    .unwrap();
    let rendered = print::to_string(&long);
    assert!(rendered.contains("{\n    let first_long_identifier"), "unexpected layout:\n{rendered}");
    assert!(rendered.ends_with("\n}"), "unexpected closing brace:\n{rendered}");

    let mut ts1 = tokens::alloc_ts(16);
    std::rc::Rc::make_mut(&mut ts1).push(Tree::Token(Tok::Op(tokens::Op::ch(b'+')), ALONE, sp));
    let (rc_ptr, vec_ptr) = (std::rc::Rc::as_ptr(&ts1), ts1.as_ptr());
    tokens::recycle_ts(ts1);
    let ts2 = tokens::alloc_ts(8);
    assert_eq!((std::rc::Rc::as_ptr(&ts2), ts2.as_ptr()), (rc_ptr, vec_ptr));
    assert!(ts2.is_empty() && ts2.capacity() >= 16);

    let mut ts_shared = tokens::alloc_ts(4);
    std::rc::Rc::make_mut(&mut ts_shared).push(Tree::Token(Tok::Op(tokens::Op::ch(b'-')), ALONE, sp));
    let (shared_ptr, ts_keep) = (std::rc::Rc::as_ptr(&ts_shared), ts_shared.clone());
    tokens::recycle_ts(ts_shared);
    let other = tokens::alloc_ts(0);
    assert_eq!(ts_keep.len(), 1);
    assert_ne!(std::rc::Rc::as_ptr(&other), shared_ptr);
    for t in [other, ts_keep] { tokens::recycle_ts(t); }

    let big = tokens::alloc_ts(600);
    assert!(big.capacity() >= 600);
    tokens::recycle_ts(big);
    let after_big = tokens::alloc_ts(0);
    assert!(after_big.capacity() <= 512);
    tokens::recycle_ts(after_big);

    let mut src = tokens::alloc_ts(4);
    std::rc::Rc::make_mut(&mut src).push(Tree::Token(Tok::Op(tokens::Op::ch(b'*')), ALONE, sp));
    let src_ptr = std::rc::Rc::as_ptr(&src);
    let mut dst = Vec::new();
    tokens::push_owned(&mut dst, src);
    let reused = tokens::alloc_ts(0);
    assert_eq!((dst.len(), std::rc::Rc::as_ptr(&reused)), (1, src_ptr));
    for t in [reused, ts2] { tokens::recycle_ts(t); }

    let mut glued = vec![Tree::Token(Tok::Op(tokens::Op::ch(b':')), JOINT, sp)];
    let inner = lex::lex_stream("ok", sp).unwrap();
    let mut rhs = tokens::alloc_ts(4);
    let rv = std::rc::Rc::get_mut(&mut rhs).unwrap();
    rv.push(Tree::Token(Tok::Op(tokens::Op::ch(b':')), JOINT_HIDDEN, sp));
    rv.push(Tree::Group { delim: PAREN, open: sp, close: sp, open_spacing: ALONE, close_spacing: ALONE, stream: inner });
    let rhs_ptr = std::rc::Rc::as_ptr(&rhs);
    tokens::push_owned(&mut glued, rhs);
    assert_eq!(glued.len(), 2);
    assert!(matches!(glued[0], Tree::Token(Tok::Op(op), JOINT_HIDDEN, _) if op.as_str() == "::"));
    assert!(matches!(glued[1], Tree::Group { delim: PAREN, .. }));
    let rhs_reused = tokens::alloc_ts(0);
    assert_eq!(std::rc::Rc::as_ptr(&rhs_reused), rhs_ptr);
    tokens::recycle_ts(rhs_reused);

    assert_eq!(tokens::Txt::new("").as_str(), "");
    tokens::reset_text();
    let slab = "a".repeat(16_000);
    let first_addrs: Vec<usize> = (0..8).map(|_| tokens::Txt::new(&slab).as_str().as_ptr() as usize).collect();
    tokens::reset_text();
    let second_addrs: Vec<usize> = (0..8).map(|_| tokens::Txt::new(&slab).as_str().as_ptr() as usize).collect();
    assert_eq!(first_addrs, second_addrs, "warm TEXT chunks must be reused identically after reset_text");

    let src_buf: Vec<u8> = (0..80u8).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
    let mut dst_buf = vec![0u8; 80];
    for n in [0usize, 1, 7, 8, 9, 15, 16, 31, 32, 63, 64, 65, 72] {
        dst_buf.fill(0);
        wire::copy(src_buf.as_ptr() as usize, dst_buf.as_mut_ptr() as usize, n);
        assert_eq!(&dst_buf[..n], &src_buf[..n], "aligned wire::copy failed for n={n}");
        dst_buf.fill(0);
        wire::copy(src_buf.as_ptr() as usize + 1, dst_buf.as_mut_ptr() as usize + 3, n);
        assert_eq!(&dst_buf[3..3 + n], &src_buf[1..1 + n], "unaligned wire::copy failed for n={n}");
    }
    let mut fw = wire::W::with_capacity(64);
    fw.begin_frame();
    fw.u32(0x1234_5678);
    fw.str("ok");
    fw.finish_frame();
    let frame = fw.as_slice();
    assert_eq!(u32::from_le_bytes(frame[0..4].try_into().unwrap()) as usize, frame.len() - 4);

    let (mut w_raw, mut w_ref) = (wire::W::with_capacity(64), wire::W::with_capacity(64));
    w_raw.put_punct_raw(b'+', true, 0x0102_0304);
    w_ref.u8(1); w_ref.u8(b'+'); w_ref.bool(true); w_ref.u32(0x0102_0304);
    assert_eq!(w_raw.as_slice(), w_ref.as_slice());

    w_raw.clear(); w_ref.clear();
    w_raw.put_group_raw(PAREN, 7, 11, 13, 17);
    w_ref.u8(0); w_ref.u8(PAREN); w_ref.u8(0);
    for v in [7, 11, 13, 17] { w_ref.u32(v); }
    assert_eq!(w_raw.as_slice(), w_ref.as_slice());

    tokens::reset_text();
}

#[test]
fn strip_host_syms_honors_pm_debug_and_rust_backtrace() {
    assert!(should_strip_host_syms(false, None));
    assert!(should_strip_host_syms(false, Some("")));
    assert!(should_strip_host_syms(false, Some("0")));
    assert!(!should_strip_host_syms(false, Some("1")));
    assert!(!should_strip_host_syms(false, Some("full")));
    assert!(!should_strip_host_syms(true, None));
    assert!(!should_strip_host_syms(true, Some("0")));
}

#[test]
fn static_scan_pm_decls_extracts_plain_and_bails_on_dynamic() {
    let cfgs = vec!["feature=full".to_string()];
    let src = r##"
        #![allow(unused)]
        extern crate proc_macro;
        use proc_macro::TokenStream;
        /* nested /* comment with #[proc_macro] */ */
        const MAGIC: &str = "#[proc_macro] pub fn fake() {}";
        const RAW: &str = r#"#[proc_macro] pub fn fake2() {}"#;
        const CH: char = '{';
        macro_rules! helper { () => {}; }
        const fn helper_const() -> usize { 1 }

        /// doc comment
        #[proc_macro_derive(MyDerive, attributes(foo, bar,))]
        pub fn my_derive(input: TokenStream) -> TokenStream { input }

        #[cfg(feature = "full")]
        #[proc_macro_attribute]
        pub fn my_attr(_a: TokenStream, i: TokenStream) -> TokenStream { i }

        #[cfg(feature = "disabled")]
        #[proc_macro]
        pub fn gated_off(i: TokenStream) -> TokenStream { i }

        #[cfg(false)]
        compile_error!("unreachable");

        #[proc_macro]
        pub fn r#match(i: TokenStream) -> TokenStream { i }
    "##;
    use concorde_expand::procmacro::{ATTR, BANG, DERIVE};
    assert_eq!(
        scan::scan_crate(src, &cfgs, &[]),
        Some(vec![
            (DERIVE, "MyDerive".into(), vec!["foo".into(), "bar".into()]),
            (ATTR, "my_attr".into(), vec![]),
            (BANG, "match".into(), vec![]),
        ])
    );

    let syn_src = r#"
        use synstructure::decl_derive;
        decl_derive!([StableHash, attributes(stable_hash)] => stable_hash::derive);
        #[cfg(feature = "disabled")]
        synstructure::decl_derive!([Skipped] => skip_fn);
        #[proc_macro]
        pub fn late_bang(i: TokenStream) -> TokenStream { i }
        decl_derive! { [PrintAttribute] => print_attr }
    "#;
    assert_eq!(scan::scan_crate(syn_src, &cfgs, &[]), None);
    assert_eq!(
        scan::scan_crate(syn_src, &cfgs, &["synstructure"]),
        Some(vec![
            (BANG, "late_bang".into(), vec![]),
            (DERIVE, "StableHash".into(), vec!["stable_hash".into()]),
            (DERIVE, "PrintAttribute".into(), vec![]),
        ])
    );

    let hack_src = "#[proc_macro_hack] pub fn langid(x: T) -> T { x }";
    assert_eq!(scan::scan_crate(hack_src, &cfgs, &[]), None);
    assert_eq!(
        scan::scan_crate(hack_src, &cfgs, &["proc_macro_hack"]),
        Some(vec![
            (DERIVE, "_proc_macro_hack_langid".into(), vec![]),
            (BANG, "proc_macro_hack_langid".into(), vec![]),
        ])
    );

    let darling_src = r#"
        #[derive(FromDeriveInput)]
        #[darling(attributes(setters))]
        struct Opts { x: bool }
        #[proc_macro_derive(Setters, attributes(setters))]
        pub fn derive_setters(x: T) -> T { x }
    "#;
    assert_eq!(scan::scan_crate(darling_src, &cfgs, &[]), None);
    assert_eq!(
        scan::scan_crate(darling_src, &cfgs, &["darling"]),
        Some(vec![(DERIVE, "Setters".into(), vec!["setters".into()])])
    );
    assert_eq!(
        scan::scan_crate("#[darling(a)] pub fn not_struct(x: T) -> T { x }", &cfgs, &["darling"]),
        None
    );

    let cfg_attr_src = r#"
        #[cfg_attr(not(feature = "full"), proc_macro_derive(DeriveWhere, attributes(derive_where)))]
        #[cfg_attr(feature = "full", proc_macro_derive(DeriveWhere, attributes(derive_where, serde)))]
        pub fn derive_where_actual(x: T) -> T { x }
    "#;
    assert_eq!(
        scan::scan_crate(cfg_attr_src, &cfgs, &[]),
        Some(vec![(DERIVE, "DeriveWhere".into(), vec!["derive_where".into(), "serde".into()])])
    );
    assert_eq!(
        scan::scan_crate(cfg_attr_src, &[], &[]),
        Some(vec![(DERIVE, "DeriveWhere".into(), vec!["derive_where".into()])])
    );

    let local_mac_src = r#"
        macro_rules! create_derive(
            ($feat:literal, $tr:ident, $fn_name:ident $(,$attr:ident)* $(,)?) => {
                #[cfg(feature = $feat)]
                #[proc_macro_derive($tr, attributes($($attr),*))]
                #[doc = include_str!(concat!("../doc/", $feat, ".md"))]
                pub fn $fn_name(i: T) -> T { i }
            }
        );
        macro_rules! impl_bangs {
            ($($n:ident)*) => { $(#[proc_macro] pub fn $n(i: T) -> T { i })* };
        }
        create_derive!("full", Add, add_derive, add);
        create_derive!("disabled", Sub, sub_derive, sub);
        create_derive!("full", Constructor, ctor_derive);
        impl_bangs![date time];
        #[proc_macro_derive(Legacy)]
        pub fn derive_legacy(i: T) -> T { i }
    "#;
    assert_eq!(
        scan::scan_crate(local_mac_src, &cfgs, &[]),
        Some(vec![
            (DERIVE, "Legacy".into(), vec![]),
            (DERIVE, "Add".into(), vec!["add".into()]),
            (DERIVE, "Constructor".into(), vec![]),
            (BANG, "date".into(), vec![]),
            (BANG, "time".into(), vec![]),
        ])
    );

    let unsynn_src = "unsynn! { struct Helper { x: Ident } } #[proc_macro] pub fn all_tuples(i: T) -> T { i }";
    assert_eq!(scan::scan_crate(unsynn_src, &cfgs, &[]), None);
    assert_eq!(scan::scan_crate(unsynn_src, &cfgs, &["unsynn"]), Some(vec![(BANG, "all_tuples".into(), vec![])]));

    let attr_derive_src = "#[derive(FromAttr)] #[attribute(ident = get_size)] struct Opts; #[proc_macro_derive(GetSize)] pub fn gs(i: T) -> T { i }";
    assert_eq!(scan::scan_crate(attr_derive_src, &cfgs, &[]), None);
    assert_eq!(
        scan::scan_crate(attr_derive_src, &cfgs, &["attribute_derive"]),
        Some(vec![(DERIVE, "GetSize".into(), vec![])])
    );

    let pm_wrap_src = r#"
        #[proc_macro_attribute]
        pub fn first_attr(a: T, i: T) -> T { i }
        #[proc_macro]
        #[proc_macro_error]
        pub fn wrapped_bang(i: T) -> T { i }
        #[proc_macro_derive(SecondDerive)]
        pub fn second(i: T) -> T { i }
    "#;
    assert_eq!(scan::scan_crate(pm_wrap_src, &cfgs, &[]), None);
    assert_eq!(
        scan::scan_crate(pm_wrap_src, &cfgs, &["proc_macro_error2"]),
        Some(vec![
            (ATTR, "first_attr".into(), vec![]),
            (DERIVE, "SecondDerive".into(), vec![]),
            (BANG, "wrapped_bang".into(), vec![]),
        ])
    );
    let manyhow_src = "#[manyhow(impl_fn)] #[proc_macro_derive(FromAttr, attributes(attr))] pub fn f(i: T) -> T { i }";
    assert_eq!(scan::scan_crate(manyhow_src, &cfgs, &["manyhow"]), None);
    assert_eq!(scan::scan_crate("#[manyhow] pub fn solo(i: T) -> T { i }", &cfgs, &["manyhow"]), None);

    let tmp = std::env::temp_dir().join(format!("concorde-scan-dep-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let dep_root = tmp.join("dep.rs");
    let pm_root = tmp.join("pm.rs");
    std::fs::write(
        &dep_root,
        r#"
        #[macro_export]
        macro_rules! implement {
            ($p:expr) => {
                #[proc_macro_derive(ShaderType, attributes(shader))]
                pub fn derive_shader_type(i: T) -> T { i }
            };
        }
        "#,
    )
    .unwrap();
    std::fs::write(&pm_root, "implement!(my_path());").unwrap();
    let dep_graph = Graph {
        libs: vec![
            Manifest { name: "encase_derive_impl".into(), crate_type: "lib".into(), root: dep_root, edition: 2021, ..Default::default() },
            Manifest { name: "bevy_encase_derive".into(), crate_type: "proc-macro".into(), root: pm_root, edition: 2021, ..Default::default() },
        ],
        deps: vec![vec![], vec![("encase_derive_impl".into(), 0)]],
        paths: vec![PathBuf::new(); 2],
        user: vec![],
    };
    let dep_decls = scan::scan_decls(&dep_graph, &[1]).unwrap();
    assert_eq!(dep_decls.len(), 1);
    assert_eq!((dep_decls[0].1.kind, dep_decls[0].1.name.as_str(), dep_decls[0].1.attrs.as_slice()), (DERIVE, "ShaderType", &["shader".to_string()][..]));
    let _ = std::fs::remove_dir_all(&tmp);

    for dynamic in [
        "include!(\"gen.rs\"); #[proc_macro] pub fn a(x: T) -> T { x }",
        "decl_derive!([Foo] => foo_impl);",
        "#[proc_macro_hack] pub fn langid(x: T) -> T { x }",
        "#[proc_macro_hack(only_hack_old_rustc)] pub fn langid(x: T) -> T { x }",
        "#[manyhow] pub fn attr(x: T) -> T { x }",
        "#[cfg_attr(unknown_pred(a), proc_macro)] pub fn a(x: T) -> T { x }",
        "#[cfg_attr(feature = \"full\", manyhow)] pub fn a(x: T) -> T { x }",
        "#[cfg(unknown_pred(a, b))] #[proc_macro] pub fn a(x: T) -> T { x }",
    ] {
        assert_eq!(scan::scan_crate(dynamic, &cfgs, &[]), None, "expected bail-out for: {dynamic}");
    }
}

#[test]
fn bridge_abi_adapts_to_1_99_and_1_100_nightly_layouts_and_catches_server_panics() {
    let src_199 = r#"
        /// ```rust,ignore
        /// fn ts_clone(stream: &MyTokenStream) -> MyTokenStream;
        /// ```
        macro_rules! with_api {
            ($m:ident, $TokenStream: path, $Span: path, $Symbol: path) => {
                $m! {
                    fn injected_env_var(var: &str) -> Option<String>;
                    fn track_env_var(var: &str, value: Option<&str>);
                    fn track_path(path: &str);
                    fn literal_from_str(s: &str) -> Result<Literal<$Span, $Symbol>, String>;
                    fn emit_diagnostic(diagnostic: Diagnostic<$Span>);
                    fn ts_drop(stream: $TokenStream);
                    fn ts_clone(stream: &$TokenStream) -> $TokenStream;
                    fn ts_is_empty(stream: &$TokenStream) -> bool;
                    fn ts_expand_expr(stream: &$TokenStream) -> Result<$TokenStream, ()>;
                    fn ts_from_str(src: &str) -> Result<$TokenStream, String>;
                    fn ts_to_string(stream: &$TokenStream) -> String;
                    fn ts_from_token_tree(tree: TokenTree<$TokenStream, $Span, $Symbol>) -> $TokenStream;
                    fn ts_concat_trees(base: Option<$TokenStream>, trees: Vec<TokenTree<$TokenStream, $Span, $Symbol>>) -> $TokenStream;
                    fn ts_concat_streams(base: Option<$TokenStream>, streams: Vec<$TokenStream>) -> $TokenStream;
                    fn ts_into_trees(stream: $TokenStream) -> Vec<TokenTree<$TokenStream, $Span, $Symbol>>;
                    fn span_debug(span: $Span) -> String;
                    fn span_parent(span: $Span) -> Option<$Span>;
                    fn span_source(span: $Span) -> $Span;
                    fn span_byte_range(span: $Span) -> Range<usize>;
                    fn span_start(span: $Span) -> $Span;
                    fn span_end(span: $Span) -> $Span;
                    fn span_line(span: $Span) -> usize;
                    fn span_column(span: $Span) -> usize;
                    fn span_file(span: $Span) -> String;
                    fn span_local_file(span: $Span) -> Option<String>;
                    fn span_join(span: $Span, other: $Span) -> Option<$Span>;
                    fn span_subspan(span: $Span, start: Bound<usize>, end: Bound<usize>) -> Option<$Span>;
                    fn span_resolved_at(span: $Span, at: $Span) -> $Span;
                    fn span_source_text(span: $Span) -> Option<String>;
                    fn span_save_span(span: $Span) -> usize;
                    fn span_recover_proc_macro_span(id: usize) -> $Span;
                    fn symbol_normalize_and_validate_ident(string: &str) -> Result<$Symbol, ()>;
                }
            };
        }
    "#;
    let m199 = parse_bridge_api_methods(src_199);
    assert_eq!(m199.len(), 32);
    let t199 = wire_to_canon(&m199);
    assert_eq!(t199, (0u8..32).collect::<Vec<_>>());
    assert!(render_bridge_abi(&m199).contains("&[0, 1, 2, 3, 4, 5,"));

    let src_1100 = src_199.replace("fn injected_env_var(var: &str) -> Option<String>;", "");
    let m1100 = parse_bridge_api_methods(&src_1100);
    assert_eq!(m1100.len(), 31);
    let t1100 = wire_to_canon(&m1100);
    assert_eq!(t1100, (1u8..32).collect::<Vec<_>>());
    assert_eq!(t1100[4], 5);
    assert_eq!(t1100[30], 31);
    assert!(render_bridge_abi(&m1100).contains("&[1, 2, 3, 4, 5,"));

    let src_future = r#"
        macro_rules! with_api {
            ($m:ident, $T:path, $S:path, $Y:path) => {
                $m! {
                    /* comment with fn fake() */
                    fn span_debug(s: $S) -> String;
                    fn brand_new_future_op(x: u8);
                    fn ts_drop(s: $T);
                }
            };
        }
    "#;
    let mf = parse_bridge_api_methods(src_future);
    assert_eq!(mf, vec!["span_debug", "brand_new_future_op", "ts_drop"]);
    assert_eq!(wire_to_canon(&mf), vec![15, u8::MAX, 5]);
    assert_eq!(wire_to_canon(&[]), (0u8..32).collect::<Vec<_>>());

    struct PanickingDispatch;
    impl bridge::Dispatch for PanickingDispatch {
        fn dispatch(&mut self, _req: &[u8]) -> &[u8] {
            panic!("boom inside server dispatch");
        }
    }
    extern "C" fn invoke_once(cfg: bridge::BridgeConfig) -> bridge::Buffer {
        #[repr(C)]
        struct RawClosure {
            call: extern "C" fn(*mut u8, bridge::Buffer) -> bridge::Buffer,
            env: *mut u8,
        }
        #[repr(C)]
        struct RawCfg {
            input: bridge::Buffer,
            dispatch: RawClosure,
            force_show_panics: bool,
        }
        // SAFETY: `RawCfg` matches `bridge::BridgeConfig` field-for-field (`#[repr(C)]`).
        let raw: RawCfg = unsafe { std::mem::transmute(cfg) };
        (raw.dispatch.call)(raw.dispatch.env, raw.input)
    }
    let mut d = PanickingDispatch;
    let out = bridge::run(invoke_once, vec![99], &mut d);
    let mut r = wire::R::new(out.bytes());
    assert_eq!(r.u8(), 1, "expected Result::Err tag");
    assert_eq!(r.opt_str(), Some("boom inside server dispatch"));
}

#[test]
fn formats_host_errors_without_nul_and_names_decl_mismatches() {
    let wrapped = format_host_build_error(&format!("{}could not compile: 2 type errors", crate::errors::ALREADY_REPORTED_PREFIX));
    assert_eq!(wrapped, "building the proc-macro host: could not compile: 2 type errors");
    assert!(!wrapped.contains('\0'));

    let expected = vec![(0, 0, "Serialize".into(), vec![]), (0, 0, "Deserialize".into(), vec![])];
    let actual = vec![(0, 0, "Serialize".into(), vec![]), (0, 0, "Other".into(), vec![])];
    let msg = decl_mismatch_error(&expected, &actual);
    assert!(msg.contains("listed 2 macros vs 2 expected"), "{msg}");
    assert!(msg.contains("expected `Deserialize`"), "{msg}");
    assert!(msg.contains("host reported `Other`"), "{msg}");
}

#[test]
fn pm_host_cache_roundtrip_invalidation_and_key_sensitivity() {
    use concorde_expand::procmacro::{ATTR, DERIVE, PmDecl};

    let tmp = std::env::temp_dir().join(format!("concorde-pm-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let src_dir = tmp.join("crate_a");
    let cache_dir = tmp.join("concorde-pm-cache");
    std::fs::create_dir_all(&src_dir).unwrap();
    let root_rs = src_dir.join("lib.rs");
    let helper_rs = src_dir.join("helper.rs");
    std::fs::write(&root_rs, "mod helper;\n#[proc_macro_derive(Foo)] pub fn foo() {}\n").unwrap();
    std::fs::write(&helper_rs, "pub fn bar() -> u32 { 1 }\n").unwrap();
    let fake_exe = tmp.join("fake_host");
    std::fs::write(&fake_exe, b"#!/bin/sh\nexit 0\n").unwrap();

    let cfg = Cfg::default();
    let mut g = Graph {
        libs: vec![Manifest {
            name: "my_pm".into(),
            crate_type: "proc-macro".into(),
            edition: 2021,
            root: root_rs.clone(),
            cfgs: vec!["feature=a".into()],
            ..Default::default()
        }],
        deps: vec![vec![]],
        paths: vec![PathBuf::new()],
        user: vec![(alias(0), 0)],
    };

    let k1 = cache::compute_key(&cfg, &g, false, false).expect("key");
    let k_o2 = cache::compute_key(&cfg, &g, true, false).expect("key o2");
    let k_ovf = cache::compute_key(&cfg, &g, false, true).expect("key ovf");
    assert_ne!(k1, k_o2, "o2 flag must change cache key");
    assert_ne!(k1, k_ovf, "overflow_checks must change cache key");
    g.libs[0].cfgs.push("feature=b".into());
    let k_cfg = cache::compute_key(&cfg, &g, false, false).expect("key cfg");
    assert_ne!(k1, k_cfg, "crate cfgs must change cache key");
    g.libs[0].cfgs.pop();
    assert_eq!(cache::compute_key(&cfg, &g, false, false).unwrap(), k1);

    // Cold lookup misses.
    assert!(cache::lookup(&cache_dir, k1).is_none());

    // Store and verify hit.
    let decls = vec![
        (0u32, PmDecl { name: "Foo".into(), kind: DERIVE, index: 0, attrs: vec!["foo".into()] }),
        (0u32, PmDecl { name: "bar".into(), kind: ATTR, index: 1, attrs: vec![] }),
    ];
    let serial = vec![false];
    let inputs = cache::collect_host_input_paths(&g);
    cache::store(&cache_dir, k1, &fake_exe, &decls, &serial, &inputs).expect("store");
    let hit = cache::lookup(&cache_dir, k1).expect("cache hit");
    assert_eq!(hit.decls.len(), 2);
    assert_eq!(hit.decls[0].1.name, "Foo");
    assert_eq!(hit.decls[0].1.attrs, vec!["foo".to_string()]);
    assert_eq!(hit.serial_crates, vec![false]);
    assert!(hit.exe.is_file());

    // Editing a submodule file (`helper.rs`) must immediately invalidate the cached host!
    std::fs::write(&helper_rs, "pub fn bar() -> u32 { 42 }\n").unwrap();
    assert!(cache::lookup(&cache_dir, k1).is_none(), "editing tracked submodule must invalidate cache");

    // Re-store, then corrupt the cached binary -> must invalidate!
    let inputs = cache::collect_host_input_paths(&g);
    cache::store(&cache_dir, k1, &fake_exe, &decls, &serial, &inputs).expect("re-store");
    assert!(cache::lookup(&cache_dir, k1).is_some());
    std::fs::write(&hit.exe, b"corrupted").unwrap();
    assert!(cache::lookup(&cache_dir, k1).is_none(), "modifying cached host binary must invalidate cache");

    // Re-store, then corrupt meta checksum -> must invalidate!
    cache::store(&cache_dir, k1, &fake_exe, &decls, &serial, &inputs).expect("re-store 2");
    let meta_path = cache_dir.join(format!("{k1:032x}.meta"));
    let mut meta_bytes = std::fs::read(&meta_path).unwrap();
    *meta_bytes.last_mut().unwrap() ^= 0xff;
    std::fs::write(&meta_path, &meta_bytes).unwrap();
    assert!(cache::lookup(&cache_dir, k1).is_none(), "corrupted meta checksum must invalidate cache");

    // OUT_DIR generated file edit must invalidate the cached host!
    let out_dir = tmp.join("out_dir");
    std::fs::create_dir_all(&out_dir).unwrap();
    let gen_rs = out_dir.join("version.rs");
    std::fs::write(&gen_rs, "pub const VER: u32 = 1;\n").unwrap();
    g.libs[0].env.push(("OUT_DIR".into(), out_dir.to_string_lossy().into_owned()));
    let k_od = cache::compute_key(&cfg, &g, false, false).expect("key out_dir");
    assert_ne!(k_od, k1);
    cache::store_if_missing(&cache_dir, k_od, &fake_exe, &decls, &serial, &g);
    assert!(cache::lookup(&cache_dir, k_od).is_some());
    std::fs::write(&gen_rs, "pub const VER: u32 = 2;\n").unwrap();
    assert!(cache::lookup(&cache_dir, k_od).is_none(), "editing OUT_DIR generated file must invalidate cache");

    // Non-blocking publish lock must NEVER block when contended (proving AB-BA deadlock with GPU lock is impossible).
    let k_contended = k_od ^ 0x5555_aaaa_u128;
    let held = cache::try_lock_key(&cache_dir, k_contended).expect("first non-blocking lock must succeed");
    assert!(cache::try_lock_key(&cache_dir, k_contended).is_none(), "contended lock must return None immediately");
    cache::store_if_missing_paths(&cache_dir, k_contended, &fake_exe, &decls, &serial, &inputs);
    assert!(cache::lookup(&cache_dir, k_contended).is_none(), "contended store_if_missing must skip non-blockingly");
    drop(held);
    cache::store_if_missing_paths(&cache_dir, k_contended, &fake_exe, &decls, &serial, &inputs);
    assert!(cache::lookup(&cache_dir, k_contended).is_some(), "uncontended store_if_missing must publish");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn pm_bridge_error_formatting_and_server_env_seeding() {
    let wrapped = host::format_host_stopped("`Template`", "signal: 5 (SIGTRAP)");
    assert!(wrapped.starts_with("proc macro `Template`: the proc-macro host stopped"), "{wrapped}");
    assert!(!wrapped.contains("``"), "must never double-wrap backticks: {wrapped}");
    let bare = host::format_host_stopped("starting", "exit status: 1");
    assert!(bare.starts_with("proc macro `starting`: the proc-macro host stopped"), "{bare}");
    let empty = host::format_host_stopped("", "signal: 9 (SIGKILL)");
    assert!(empty.starts_with("the proc-macro host stopped"), "{empty}");

    let server_rs = SERVER.iter().find(|(p, _)| *p == "server.rs").unwrap().1;
    assert!(server_rs.contains("fn is_crate_env_key"), "server.rs must seed crate_keys from inherited Cargo env");
    let methods_rs = SERVER.iter().find(|(p, _)| *p == "server/methods.rs").unwrap().1;
    assert!(methods_rs.contains("a <= b && b <= len"), "span_subspan must allow valid empty subspans (a == b)");
}

#[test]
fn pending_is_ready_distinguishes_building_from_cached_spawn() {
    let building = Pending(Arc::new(Shared::new(true)));
    assert!(!building.is_ready(), "actively building host must report !is_ready()");
    let cached = Pending(Arc::new(Shared::new_with(true, true)));
    assert!(cached.is_ready(), "cached-host spawn with zero build contention must report is_ready()");
}
