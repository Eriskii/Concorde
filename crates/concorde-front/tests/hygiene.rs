//! Hygiene of locals in the body resolver: a local a `macro_rules!` body introduces is invisible to the call site's
//! names and the other way round, while a `macro_rules!` declared inside a body sees the locals around its
//! declaration (`run_unchecked_loop!` in `from_str_radix`), not one declared after it with the same name (tests/ui
//! `hygiene/hygiene.rs`). Run with `--test-threads=1`.

mod common;

use concorde_front::{Options, run};
use concorde_load::UserCrate;
use concorde_resolve::consts::res;
use concorde_syntax::ast as k;

const SRC: &str = "
macro_rules! shadow { ($e:expr) => {{ let b = 10u16; $e + b }} }
fn f(b: u16) -> u16 { shadow!(b) }
fn g() -> u32 { let x = 1; macro_rules! get { () => { x } } get!() }
fn h() -> u32 { let y = 0u32; macro_rules! gy { () => { y } } let y = 1u32; gy!() + y }
fn main() { let _ = (f(1), g(), h()); }
";

#[test]
fn macro_locals_are_hygienic() {
    let dir = std::env::temp_dir().join(format!("concorde-hygiene-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let root = dir.join("main.rs");
    std::fs::write(&root, SRC).unwrap();
    let mut o = Options::new(common::library_dir());
    o.bodies = true;
    o.user = Some(UserCrate {
        name: "hyg".into(),
        root: root.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let f = run(&o, std::time::Instant::now()).expect("front");
    let s = &f.staged;
    let (head, parent, tl) = (s.head.as_slice(), s.parent.as_slice(), s.tok_lo.as_slice());
    let text = |n: u32| {
        let t = tl[n as usize] as usize;
        String::from_utf8_lossy(f.ex.src.text(f.ex.toks.lo[t], f.ex.toks.hi[t])).to_string()
    };
    let under = |mut n: u32, kind: u16| {
        while n != u32::MAX {
            if k::kind_of(head[n as usize]) == kind {
                return true;
            }
            n = parent[n as usize];
        }
        false
    };
    // The user crate is the last one; its records are the E_PATHs `b` and `x` of its bodies.
    let user_lo = f.merged.range.last().unwrap().0;
    let br = f.body_paths.as_ref().unwrap();
    let (mut call_site, mut in_macro, mut outer) = (0, 0, 0);
    let (mut y_macro, mut y_call) = (vec![], vec![]);
    for r in br.recs.iter().filter(|r| r[0] >= user_lo && k::kind_of(head[r[0] as usize]) == k::E_PATH) {
        let name = text(r[0]);
        if name != "b" && name != "x" && name != "y" {
            continue;
        }
        assert_eq!(res::class(r[1]), res::LOCAL, "`{name}` at node {} is a local", r[0]);
        let bind = res::payload(r[1]);
        let from_macro = s.tok_ctx.as_slice()[tl[r[0] as usize] as usize] != 0;
        match (name.as_str(), from_macro) {
            // `$e` is the caller's `b`: the parameter, not the macro's `let b`.
            ("b", false) => {
                assert!(under(bind, k::PARAM), "the call site's `b` is the parameter");
                call_site += 1;
            }
            ("b", true) => {
                assert!(under(bind, k::STMT_LET), "the macro's `b` is its own `let b`");
                in_macro += 1;
            }
            // `x` in the body of a macro declared after `let x`: that `let`.
            ("x", true) => {
                assert!(under(bind, k::STMT_LET));
                outer += 1;
            }
            // `y` in `gy!`: the `let y` before the macro's declaration, not the one after it, which the caller's
            // `y` names.
            ("y", true) => y_macro.push(bind),
            ("y", false) => y_call.push(bind),
            _ => {}
        }
    }
    assert_eq!((call_site, in_macro, outer), (1, 1, 1));
    assert_eq!((y_macro.len(), y_call.len()), (1, 1));
    assert!(y_macro[0] < y_call[0], "`gy!`'s `y` is the first `let y` ({} vs {})", y_macro[0], y_call[0]);
    let _ = std::fs::remove_dir_all(dir);
}
