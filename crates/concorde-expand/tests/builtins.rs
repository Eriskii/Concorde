//! Builtin macros on standalone snippets (no arena): `name!(args);` in the text is expanded and printed.
mod support;
use concorde_expand::arena::{Arena, NONE};
use concorde_expand::builtins::{Call, builtin_id, expand_builtin};
use concorde_expand::driver::{CrateInfo, ExpandInput, Expander, FileMeta};
use concorde_expand::print::tokens_to_string;

fn run(code: &str) -> Vec<String> {
    let (toks, src, syms) = support::lex(code);
    let n = toks.len();
    let mut ex = Expander::new(ExpandInput {
        toks,
        src,
        syms,
        arena: Arena::default(),
        crates: vec![CrateInfo {
            name: "mycrate".into(),
            edition: 2024,
            root: 0,
            cfg: concorde_expand::cfg::CfgSet::from_lines(["unix", "target_os=macos", "feature=\"x\""]),
            env: vec![("MY_VAR".into(), "hello".into())],
            deps: vec![],
        }],
    });
    ex.files = vec![FileMeta { path: "/lib/library/core/src/lib.rs".into(), start: 0 }];
    let mut out = vec![];
    let mut i = 0;
    while i + 2 < n {
        if ex.toks.kind[i] == 0
            && ex.toks.aux[i + 1] == b'!' as u32
            && ex.toks.kind[i + 1] == 12
            && concorde_expand::tok::kind::is_open(ex.toks.kind[i + 2])
        {
            let name = ex.sym_text(ex.toks.aux[i]);
            let id = builtin_id(&name);
            let close = concorde_expand::tok::group_end(&ex.toks.view(), i + 2, n);
            if id != 0 {
                let call = Call { node: NONE, args: (i + 3, close), path_tok: i as u32 };
                let start = ex.toks.len();
                expand_builtin(&mut ex, 0, id, &call).unwrap_or_else(|e| panic!("{name}: {e}"));
                out.push(tokens_to_string(&ex.toks, &ex.src, &ex.syms, start, ex.toks.len()));
            }
            i = close;
        }
        i += 1;
    }
    out
}

#[test]
fn strings() {
    let r = run(
        r#"stringify!(a + b, "x"); concat!("a", 1, 2.5, true, 'c', -3, stringify!(x y)); cfg!(all(unix, not(windows))); cfg!(target_os = "linux");"#,
    );
    assert_eq!(r[0], r#""a + b, \"x\"""#);
    assert_eq!(r[1], r#""a12.5truec-3x y""#);
    assert_eq!(r[2], "true");
    assert_eq!(r[3], "false");
}

#[test]
fn env_and_positions() {
    let r = run(
        "env!(\"MY_VAR\");\noption_env!(\"MY_VAR\"); option_env!(\"NOPE_NOT_SET\");\n  line!(); column!(); file!(); module_path!();",
    );
    assert_eq!(r[0], "\"hello\"");
    assert!(r[1].starts_with("$crate::option::Option::Some(\"hello\")"), "{}", r[1]);
    assert!(r[2].contains("None"), "{}", r[2]);
    assert_eq!(r[3], "3");
    assert_eq!(r[4], "12");
    assert_eq!(r[5], "\"library/core/src/lib.rs\"");
    assert_eq!(r[6], "\"mycrate\"");
}

#[test]
fn concat_idents_makes_one_identifier() {
    assert_eq!(run("concat_idents!(foo, _, bar);"), ["foo_bar"]);
}

#[test]
fn cfg_select_takes_the_first_true_arm() {
    let r = run("cfg_select! { windows => { mod a; } target_os = \"macos\" => { mod b; } _ => { mod c; } }");
    assert_eq!(r, ["mod b;"]);
    let r = run("cfg_select! { windows => { mod a; } _ => { mod c; } }");
    assert_eq!(r, ["mod c;"]);
}

#[test]
fn cfg_select_arms_may_end_with_commas() {
    let r = run("cfg_select! { windows => { mod a; }, target_os = \"macos\" => { mod b; }, _ => { mod c; } }");
    assert_eq!(r, ["mod b;"]);
    let r = run("cfg_select! { windows => { 512 }, _ => { 8 * 1024 } }");
    assert_eq!(r, ["8 * 1024"]);
}

#[test]
fn assert_condition_is_an_expression() {
    // The comma of the turbofish belongs to the condition (rustc parses it as an expression).
    let r = run("assert!(size_of::<A>() == size_of::<B<u16, N>>());");
    let cond = "size_of::< A > () == size_of::< B < u16, N >> ()";
    // The message prints the condition as rustc's AST printer does.
    let msg = "size_of::<A>() == size_of::<B<u16, N>>()";
    assert_eq!(r[0], format!("if!({cond}) {{ $crate::panicking::panic(\"assertion failed: {msg}\") }}"));
}

#[test]
fn wave110_panic_assert_unreachable_skip_nested_format_args_rounds() {
    let r = run(concat!(
        r#"core_panic!("plain msg");"#,
        r#"core_panic!("escaped {{braces}}");"#,
        r#"assert!(x > 0, "must be positive");"#,
        r#"assert!(x > 0, "got {}", x);"#,
        r#"unreachable!("impossible");"#,
        r#"unreachable!("bad kind: {:?}", k);"#,
        r#"unreachable!("bad {local}");"#,
    ));
    assert_eq!(r[0], r#"$crate::panicking::panic("plain msg")"#);
    assert!(r[1].contains("const_format_args!"), "braces must still use const_format_args: {}", r[1]);
    assert_eq!(r[2], r#"if!(x > 0) { $crate::panicking::panic("must be positive") }"#);
    assert!(r[3].contains("const_format_args!(\"got {}\", x)"), "formatted assert: {}", r[3]);
    assert_eq!(r[4], r#"$crate::panicking::panic("internal error: entered unreachable code: impossible")"#);
    assert_eq!(
        r[5],
        r#"$crate::panicking::panic_fmt($crate::const_format_args!("internal error: entered unreachable code: bad kind: {:?}", k))"#
    );
    assert!(
        r[6].contains("$crate::format_args!(\"bad {local}\")"),
        "implicit capture must preserve template token hygiene: {}",
        r[6]
    );
}
