//! The cfg evaluator and attribute reader on snippets: predicates, `cfg_attr` expansion, `#[path]`.

mod support;

use concorde_lex::cpu::CpuLexer;
use concorde_load::attrs::{self, Attr};
use concorde_load::cfgeval::{self, CfgError};
use concorde_load::cfgset::CfgSet;
use concorde_load::toks::{NONE, Toks};
use support::scratch;

/// Lexes `text`, matches delimiters, and calls `f` with the tokens.
fn with_toks<R>(text: &str, f: impl FnOnce(&Toks) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = scratch(&format!("cfg_eval_{}", N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let p = dir.join("snippet.rs");
    std::fs::write(&p, text).unwrap();
    let lexer = CpuLexer::new(1);
    let l = lexer.lex_paths(&[p]).unwrap();
    let lex = &l.lex;
    let n = lex.token_count();
    let mut tm = vec![NONE; n];
    let mut stack = Vec::new();
    for i in 0..n {
        match lex.kind()[i] {
            13 | 15 | 17 => stack.push(i),
            14 | 16 | 18 => {
                let o = stack.pop().unwrap();
                tm[o] = i as u32;
                tm[i] = o as u32;
            }
            _ => {}
        }
    }
    let t = Toks {
        kind: lex.kind(),
        flags: lex.flags(),
        lo: lex.lo(),
        hi: lex.hi(),
        aux: lex.aux(),
        tm: &tm,
        src: l.src.bytes(),
    };
    f(&t)
}

fn set() -> CfgSet {
    let mut s =
        CfgSet::for_user_crate(false, &["nightly".to_string()], &["my_cfg".to_string(), "mode=fast".to_string()]);
    s.insert_str("bootstrap_off");
    s
}

/// The value of the predicate inside `#[cfg(...)]`.
fn cfg(pred: &str) -> Result<bool, CfgError> {
    with_toks(&format!("#[cfg({pred})]"), |t| {
        let a = attrs::content(t, 0, t.len()).unwrap();
        let (lo, hi) = a.delimited_args(t).unwrap();
        cfgeval::eval(t, &set(), lo, hi)
    })
}

#[test]
fn predicates() {
    let cases: &[(&str, bool)] = &[
        ("unix", true),
        ("windows", false),
        ("true", true),
        ("false", false),
        ("target_os = \"macos\"", true),
        ("target_os = \"linux\"", false),
        ("not(target_os = \"linux\")", true),
        ("not(unix)", false),
        ("all(unix, target_pointer_width = \"64\")", true),
        ("all(unix, windows)", false),
        ("all()", true),
        ("any()", false),
        ("any(windows, unix,)", true),
        ("any(windows, target_os = \"linux\")", false),
        ("all(any(windows, unix), not(any(target_arch = \"x86_64\", target_arch = \"arm\")))", true),
        ("feature = \"nightly\"", true),
        ("feature = \"other\"", false),
        ("my_cfg", true),
        ("mode = \"fast\"", true),
        ("mode = \"slow\"", false),
        ("mode", false),
        ("target_has_atomic", true),
        ("target_has_atomic = \"64\"", true),
        ("target_feature = \"neon\"", true),
        ("target_abi = \"\"", true),
        ("debug_assertions", false),
        ("test", false),
        ("docsrs", false),
        ("r#unix", false),
    ];
    for (p, want) in cases {
        match cfg(p) {
            Ok(v) => assert_eq!(v, *want, "cfg({p})"),
            // A raw identifier is a different token text: the loader does not treat it as `unix`.
            Err(e) if *p == "r#unix" => eprintln!("{e:?}"),
            Err(e) => panic!("cfg({p}): {e:?}"),
        }
    }
}

#[test]
fn malformed_predicates_are_errors() {
    assert!(matches!(cfg("version(\"1.2\")"), Err(CfgError::UnknownFunction(_))));
    assert!(matches!(cfg("not(unix, windows)"), Err(CfgError::NotArity(_))));
    assert!(matches!(cfg("not()"), Err(CfgError::NotArity(_))));
    assert!(matches!(cfg("target_os = 1"), Err(CfgError::ExpectedString(_))));
    assert!(matches!(cfg("\"x\""), Err(CfgError::ExpectedPredicate(_))));
    assert!(matches!(cfg("unix windows"), Err(CfgError::Trailing(_))));
}

fn effective(attr: &str) -> Vec<String> {
    with_toks(&format!("#[{attr}]"), |t| {
        let a = attrs::content(t, 0, t.len()).unwrap();
        let mut out = Vec::new();
        attrs::effective(t, &set(), a, &mut |e: Attr| {
            let text: Vec<String> = (e.lo..e.hi).map(|i| String::from_utf8_lossy(t.text(i)).into_owned()).collect();
            out.push(text.join(""));
        })
        .unwrap();
        out
    })
}

#[test]
fn cfg_attr_expands_into_its_attributes() {
    assert_eq!(effective("inline"), ["inline"]);
    assert_eq!(effective("cfg_attr(unix, inline, must_use)"), ["inline", "must_use"]);
    assert_eq!(effective("cfg_attr(windows, inline)"), Vec::<String>::new());
    assert_eq!(effective("cfg_attr(unix, path = \"a, b.rs\", doc(hidden))"), ["path=\"a, b.rs\"", "doc(hidden)"]);
    assert_eq!(
        effective("cfg_attr(unix, cfg_attr(not(windows), path = \"x.rs\"), cfg(unix))"),
        ["path=\"x.rs\"", "cfg(unix)"]
    );
    assert_eq!(effective("cfg_attr(unix, cfg_attr(windows, a), b)"), ["b"]);
}

#[test]
fn cfg_and_path_among_effective_attributes() {
    let holds = |a: &str| {
        with_toks(&format!("#[{a}]"), |t| attrs::cfg_holds(t, &set(), attrs::content(t, 0, t.len()).unwrap()))
    };
    assert_eq!(holds("cfg(unix)"), Ok(true));
    assert_eq!(holds("cfg(windows)"), Ok(false));
    assert_eq!(holds("cfg_attr(unix, cfg(windows))"), Ok(false));
    assert_eq!(holds("cfg_attr(windows, cfg(windows))"), Ok(true));
    assert_eq!(holds("inline"), Ok(true));
    let path = |a: &str| {
        with_toks(&format!("#[{a}]"), |t| {
            attrs::path_value(t, &set(), attrs::content(t, 0, t.len()).unwrap())
                .unwrap()
                .map(|p| String::from_utf8_lossy(p).into_owned())
        })
    };
    assert_eq!(path("path = \"x.rs\""), Some("x.rs".into()));
    assert_eq!(path("cfg_attr(unix, path = \"y.rs\")"), Some("y.rs".into()));
    assert_eq!(path("cfg_attr(windows, path = \"y.rs\")"), None);
    assert_eq!(path("path = r#\"raw.rs\"#"), Some("raw.rs".into()));
    assert_eq!(path("inline"), None);
}

#[test]
fn attribute_content_ranges() {
    with_toks("#![cfg(unix)] #[a::b = 1]", |t| {
        let inner = attrs::content(t, 0, 8).unwrap();
        assert_eq!(inner.name(t), b"cfg");
        assert_eq!(inner.delimited_args(t), Some((5, 6)));
        assert!(attrs::content(t, 3, 8).is_none());
    });
}
