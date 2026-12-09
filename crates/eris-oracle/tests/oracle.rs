//! End-to-end tests: run the `eris-oracle` binary on the programs in `tests/cases` and check dump lines.
//! Expected values are rustc 1.99.1's own answers (the toolchain this project targets).
//!
//! Needs `RUSTC_BOOTSTRAP=1 cargo test -p eris-oracle --features rustc`.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

struct Run {
    sections: HashMap<String, Vec<String>>,
    code: i32,
    stdout: String,
    stderr: String,
}

impl Run {
    fn lines(&self, section: &str) -> &[String] {
        self.sections.get(section).unwrap_or_else(|| panic!("no section {section}; stderr:\n{}", self.stderr))
    }

    /// The lines of `section` that start with `prefix` (tag, tab, key...).
    fn with_prefix(&self, section: &str, prefix: &str) -> Vec<&String> {
        self.lines(section).iter().filter(|l| l.starts_with(prefix)).collect()
    }

    /// The single line starting with `prefix`.
    fn one(&self, section: &str, prefix: &str) -> &str {
        let v = self.with_prefix(section, prefix);
        assert_eq!(v.len(), 1, "expected one `{prefix}` line in {section}, got {v:#?}");
        v[0]
    }

    fn has(&self, section: &str, needle: &str) -> bool {
        self.lines(section).iter().any(|l| l.contains(needle))
    }
}

fn manifest() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Runs the oracle on `tests/cases/<name>.rs` as a binary crate named `name`.
fn run(name: &str, flags: &[&str]) -> Run {
    let out = Command::new(env!("CARGO_BIN_EXE_eris-oracle"))
        .current_dir(manifest())
        .env("RUST_BACKTRACE", "0")
        .args(flags)
        .args(["--edition=2024", "--crate-type=bin", "--crate-name", name])
        .arg(format!("tests/cases/{name}.rs"))
        .output()
        .expect("spawn eris-oracle");
    let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
    let mut sections: HashMap<String, Vec<String>> = HashMap::new();
    let mut cur = String::new();
    for l in stdout.lines() {
        if let Some(n) = l.strip_prefix("## ") {
            cur = n.to_string();
            sections.entry(cur.clone()).or_default();
        } else {
            sections.get_mut(&cur).expect("line before a section header").push(l.to_string());
        }
    }
    Run { sections, code: out.status.code().unwrap_or(-1), stdout, stderr: String::from_utf8_lossy(&out.stderr).into() }
}

#[test]
fn items_know_their_expansion() {
    let r = run("macros", &["--items"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let seven = r.one("items", "def\tmacros::seven\t");
    assert!(seven.contains("\tkind=fn\t") && seven.contains("\tmacro=make_fn!\t") && !seven.contains("\texpn=-\t"));
    // `one` is made by a make_fn! that itself sits in the output of make_pair!.
    assert!(r.one("items", "def\tmacros::one\t").contains("\tmacro=make_fn!\t"));
    assert!(r.one("items", "def\tmacros::make_fn!\t").contains("\tkind=macro:bang\t"));
    assert!(r.one("items", "def\tmacros::kept\t").contains("\texpn=-\t"));
    assert!(r.with_prefix("items", "def\tmacros::stripped\t").is_empty(), "cfg(any()) item must be gone");
    // Derives: one impl per derive, tagged with the derive that made it.
    for d in ["Clone", "Debug", "PartialEq"] {
        let tag = format!("\tmacro=#[derive({d})]\t");
        assert!(r.lines("items").iter().any(|l| l.contains("\tkind=impl:trait\t") && l.contains(&tag)), "{d}");
    }
    // Spans are byte offsets into the file: `seven`'s name token is exactly the text "seven".
    let src = std::fs::read_to_string(manifest().join("tests/cases/macros.rs")).unwrap();
    let at = src.find("make_fn!(seven").unwrap() + "make_fn!(".len();
    assert!(seven.contains(&format!("name_span=tests/cases/macros.rs:{at}-{}\t", at + 5)), "{seven}");
}

#[test]
fn expansions_list_invocations_and_tokens() {
    let r = run("macros", &["--expansions", "--oracle-expand", "make_fn", "--oracle-expand", "make_pair"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let exps: Vec<&String> = r.with_prefix("expansions", "exp\t");
    let by = |name: &str| exps.iter().filter(|l| l.contains(&format!("\tmacro={name}\t"))).copied().collect::<Vec<_>>();
    assert_eq!(by("make_fn").len(), 3);
    assert_eq!(by("make_pair").len(), 1);
    // The two make_fn! calls inside make_pair!'s output are one level deep and name their invoker.
    let nested: Vec<_> = by("make_fn").into_iter().filter(|l| l.contains("\tdepth=1\t")).collect();
    assert_eq!(nested.len(), 2);
    let pair_id = by("make_pair")[0].split('\t').nth(1).unwrap().to_string();
    assert!(nested.iter().all(|l| l.contains(&format!("\tinvoker={pair_id}\t"))));
    assert!(by("make_pair")[0].contains("\tdepth=0\t") && by("make_pair")[0].contains("\tkind=bang\t"));
    // macro_rules output is exact: token streams, one token per punctuation character.
    let toks = r.with_prefix("expansions", "tokens\t");
    let find = |text: &str| toks.iter().any(|l| l.ends_with(&format!("\ttext={text}")));
    assert!(find("pub fn seven ( ) - > u32 { 7 }"));
    assert!(find("pub fn one ( ) - > u32 { 1 }"));
    assert!(find("pub fn two ( ) - > u32 { 2 }"));
    assert!(find("make_fn ! ( one , 1 ) ; make_fn ! ( two , 2 ) ;"));
    assert!(r.has("expansions", "\tout_tokens=11\tout_src=trace"));
    // Derives are item-position: counted from the produced items (fully expanded form).
    assert!(
        exps.iter()
            .any(|l| l.contains("\tkind=derive\t") && l.contains("\tmacro=Clone\t") && l.contains("\tout_src=ast"))
    );
    // Builtins have no recoverable output.
    assert!(exps.iter().any(|l| l.contains("format_args_nl") && l.contains("\tout_tokens=-\tout_src=-")));
}

#[test]
fn sigs_in_canonical_syntax() {
    let r = run("generics", &["--sigs"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let s = |prefix: &str| r.one("sigs", prefix).to_string();
    assert!(
        s("fn\tgenerics::apply\t")
            .contains("\tsig=fn(&'a [u8; N], F, &'_ dyn core::fmt::Debug) -> usize\tparams='a, F, const N: usize\t")
    );
    assert!(
        s("fn\tgenerics::cb\t")
            .contains("\tsig=unsafe extern \"C\" fn(*const u8, *mut i16, fn(&'_ u8) -> bool) -> !\t")
    );
    assert!(s("adt\tgenerics::Rect\t").contains("\tparams=T = f64\t"));
    assert!(s("variant\tgenerics::Tok::Eof\t").contains("\tdiscr=7\t"));
    assert!(s("variant\tgenerics::Tok::Num\t").contains("\tdiscr=1\t"));
    assert!(s("field\tgenerics::Tok::Ident::0\t").contains("\tty=&'a str\t"));
    assert!(s("trait\tgenerics::Shape\t").contains("\tparams=Self\t"));
    assert!(s("assoc_fn\tgenerics::{impl#1}::unit\t").contains("\tquals=const\t"));
    let imp = r.with_prefix("sigs", "impl\t").into_iter().find(|l| l.contains("\tself=generics::Rect<f64>\t")).unwrap();
    assert!(imp.contains("\ttrait=generics::Shape\t") && imp.contains("\tpolarity=pos\t"));
    // The impl item remembers which trait item it implements.
    assert!(r.has("sigs", "assoc_ty\tgenerics::{impl#0}::Unit\tty=f32"));
    assert!(r.has("sigs", "\ttrait_item=generics::Shape::Unit\t"));
    // Predicates, including the implicit `Sized` and the projection from `Fn(u8) -> u8`.
    for p in [
        "p=F: core::ops::function::Fn<(u8,)>",
        "p=F: 'a",
        "p=F: core::marker::Sized",
        "p=<F as core::ops::function::FnOnce<(u8,)>>::Output == u8",
        "p=N: usize",
    ] {
        assert!(r.has("sigs", &format!("pred\tgenerics::apply\t{p}")), "{p}");
    }
    assert!(r.has("sigs", "bound\tgenerics::Shape::Unit\tp=<Self as generics::Shape>::Unit: core::marker::Copy"));
}

#[test]
fn resolve_paths_and_import_chains() {
    let r = run("resolve", &["--resolve"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let src = std::fs::read_to_string(manifest().join("tests/cases/resolve.rs")).unwrap();
    let circle = "res=def:struct:resolve::shapes::circle::Circle";
    // `Disc` in `main` resolves through a three-hop re-export chain, outermost import first.
    let disc = r.lines("resolve").iter().find(|l| l.contains("\ttext=Disc\t") && l.contains("ctx=ty")).unwrap();
    assert!(disc.contains(circle), "{disc}");
    assert!(
        disc.contains(
            "via=single:resolve::{use#1} > single:resolve::prelude_like::{use#0} > single:resolve::shapes::{use#0}"
        ),
        "{disc}"
    );
    assert!(r.has(
        "resolve",
        "ctx=expr\ttext=make_unit\tres=def:fn:resolve::shapes::circle::unit\tunresolved=0\tvia=single:resolve::{use#2}"
    ));
    // Assoc paths stop at the type: `BTreeMap::new` resolves to the struct with one segment left over.
    assert!(
        r.has("resolve", "text=BTreeMap::new\tres=def:struct:alloc::collections::btree::map::BTreeMap\tunresolved=1")
    );
    assert!(r.has("resolve", "text=Vec<Option<u8>>::new\tres=def:struct:alloc::vec::Vec\tunresolved=1"));
    assert!(r.has("resolve", "text=Self::A\tres=self_ty_alias:resolve::{impl#0}\tunresolved=1"));
    assert!(r.has("resolve", "text=Kind::A\tres=def:ctor:variant:const:resolve::Kind::A::{constructor#0}"));
    assert!(r.has("resolve", "ctx=pat\ttext=Kind::B\tres=def:ctor:variant:fn:resolve::Kind::B::{constructor#0}"));
    // Shadowing: `c.0` refers to the first `c` (`let c: Disc`), the later `c` in the print to the second.
    let first = src.find("let c: Disc").unwrap() + 4;
    let second = src.find("let c = c.0").unwrap() + 4;
    let first_ref = format!("res=local:tests/cases/resolve.rs:{first}-{}", first + 1);
    let second_ref = format!("res=local:tests/cases/resolve.rs:{second}-{}", second + 1);
    let cs: Vec<_> =
        r.with_prefix("resolve", "path\t").into_iter().filter(|l| l.contains("ctx=expr\ttext=c\t")).collect();
    assert_eq!(cs.len(), 2, "{cs:#?}");
    assert!(cs.iter().any(|l| l.contains(&first_ref)) && cs.iter().any(|l| l.contains(&second_ref)), "{cs:#?}");
    // Imports: per-namespace results; a glob names the module it imports from.
    assert!(r.has(
        "resolve",
        "ctx=use\ttext=shapes::circle::unit as make_unit\tres=value=def:fn:resolve::shapes::circle::unit"
    ));
    assert!(r.has("resolve", "ctx=use_glob\ttext=self::circle::*\tres=module=def:mod:resolve::shapes::circle"));
    // Name tables carry the chain of imports.
    assert!(r.has("resolve", "name\tresolve::shapes::Round\tns=type\tres=def:struct:resolve::shapes::circle::Circle\tvis=pub\tchain=single:resolve::shapes::{use#0}"));
    assert!(r.has("resolve", "name\tresolve::shapes::unit\tns=value\tres=def:fn:resolve::shapes::circle::unit\tvis=pub\tchain=glob:resolve::shapes::{use#1}"));
}

#[test]
fn typeck_types_callees_adjustments_captures() {
    let r = run("typeck", &["--typeck"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let main = |tag: &str| {
        r.lines("typeck")
            .iter()
            .filter(|l| l.starts_with(&format!("{tag}\ttypeck::main@tests/")))
            .cloned()
            .collect::<Vec<_>>()
    };
    let callee = main("callee");
    let has_callee = |kind: &str, def: &str| callee.iter().any(|l| l.contains(&format!("\tkind={kind}\tdef={def}\t")));
    assert!(has_callee("method_call", "core::str::{impl#0}::trim"));
    assert!(has_callee("method_call", "core::str::{impl#0}::len"));
    assert!(has_callee("index", "core::ops::index::Index::index"));
    assert!(has_callee("binary", "core::ops::arith::Add::add"));
    assert!(
        callee
            .iter()
            .any(|l| l.contains("def=core::ops::arith::Add::add") && l.contains("\targs=typeck::V, typeck::V"))
    );
    assert!(has_callee("call", "core::ops::function::FnMut::call_mut"));
    // `s.trim()` derefs String to str through `Deref`; the array argument unsizes.
    let adj = main("adjust");
    assert!(adj.iter().any(|l| l.contains("steps=deref(overloaded:not)->str; borrow(ref:not)->&str")), "{adj:#?}");
    assert!(adj.iter().any(|l| l.contains("deref(builtin)->[i32; 3]; borrow(ref:not)->&[i32; 3]; unsize->&[i32]")));
    // Closure kinds, signatures (untupled) and captures.
    let closures = main("closure");
    let kind_of =
        |n: u32| closures.iter().find(|l| l.contains(&format!("def=typeck::main::{{closure#{n}}}\t"))).unwrap().clone();
    assert!(kind_of(0).contains("\tkind=FnMut\tsig=fn(i32)"));
    assert!(kind_of(1).contains("\tkind=Fn\tsig=fn() -> usize"));
    assert!(kind_of(3).contains("\tsig=fn(i32) -> i32"));
    let cap = |c: u32| r.with_prefix("typeck", &format!("capture\ttypeck::main::{{closure#{c}}}\t"));
    assert!(cap(0)[0].contains("\tplace=count\tkind=ref_mut\tty=i32"));
    assert!(cap(1)[0].contains("\tplace=owned\tkind=value\tty=alloc::string::String"));
    assert_eq!(cap(2).len(), 2);
    assert!(cap(2).iter().all(|l| l.contains("\tkind=ref\t")));
    // Node types: the `first` binding is an i32; the operator expression has type V.
    assert!(
        r.lines("typeck")
            .iter()
            .any(|l| l.starts_with("pat\ttypeck::main@") && l.contains("\tkind=binding\tty=i32\tmode=move"))
    );
    assert!(
        r.lines("typeck")
            .iter()
            .any(|l| l.starts_with("expr\ttypeck::main@") && l.contains("\tkind=binary\tty=typeck::V"))
    );
    // A body header per root.
    assert!(
        r.one("typeck", "body\ttypeck::main\t").contains("\tkind=fn\t")
            && r.has("typeck", "body\ttypeck::takes_slice\t")
    );
}

#[test]
fn mono_items_with_exact_substitutions() {
    let r = run("mono", &["--mono"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let fns: Vec<&str> = r.lines("mono").iter().map(|l| l.split('\t').nth(1).unwrap()).collect();
    for want in [
        "mono::main",
        "mono::id<u32>",
        "mono::id<&str>",
        "mono::via_ptr",
        "mono::call<{closure mono::main::{closure#0}}>",
        "mono::main::{closure#0}",
        "mono::{impl#0}::speak",
        "mono::{impl#1}::drop",
        "core::ptr::drop_glue<mono::Guard>(mono::Guard)",
        "std::rt::lang_start<()>",
    ] {
        assert!(fns.contains(&want), "missing {want}; have {fns:#?}");
    }
    assert!(r.one("mono", "fn\tmono::main\t").contains("\tkind=item\tlinkage=external"));
    assert!(r.has("mono", "\tkind=shim:drop_glue\t") && r.has("mono", "\tkind=shim:closure_once\t"));
    // Generic items are listed once per instantiation, never in their generic form.
    assert!(!fns.contains(&"mono::id"));
}

#[test]
fn output_is_deterministic_and_sorted() {
    for case in ["macros", "generics", "typeck", "mono"] {
        let a = run(case, &["--all", "--oracle-expand", "all"]);
        let b = run(case, &["--all", "--oracle-expand", "all"]);
        assert_eq!(a.code, 0, "{case}: {}", a.stderr);
        assert_eq!(a.stdout, b.stdout, "{case}: two runs differ");
        for (name, lines) in &a.sections {
            assert!(lines.windows(2).all(|w| w[0] <= w[1]), "{case}/{name}: lines not sorted");
        }
    }
}

#[test]
fn filter_and_line_col() {
    let r = run("macros", &["--items", "--oracle-filter", "macros::Point"]);
    assert!(!r.lines("items").is_empty());
    assert!(r.lines("items").iter().all(|l| l.starts_with("def\tmacros::Point")), "{:#?}", r.lines("items"));
    let r = run("macros", &["--items", "--oracle-line-col"]);
    let main = r.one("items", "def\tmacros::main\t");
    assert!(main.contains("@"), "{main}");
    // `fn main()` starts at the beginning of its line in the case file.
    assert!(main.contains("@") && main.contains(":1-"), "{main}");
}

#[test]
fn errors_are_reported_and_dumps_survive() {
    let r = run("errors", &["--typeck"]);
    assert_eq!(r.code, 1, "{}", r.stderr);
    assert!(r.stderr.contains("mismatched types"), "{}", r.stderr);
    assert!(r.has("typeck", "body\terrors::main\t"));
}

#[test]
fn cli_needs_a_dump() {
    let out = Command::new(env!("CARGO_BIN_EXE_eris-oracle")).arg("x.rs").output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    let out = Command::new(env!("CARGO_BIN_EXE_eris-oracle")).arg("--help").output().unwrap();
    assert!(String::from_utf8_lossy(&out.stderr).contains("--typeck"));
}
