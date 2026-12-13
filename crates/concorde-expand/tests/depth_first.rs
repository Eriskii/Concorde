//! The item rounds' `macro_rules!` calls and the calls their outputs end with, expanded depth first (`driver/dfs.rs`),
//! must give exactly what the waves give: tokens, hygiene contexts and expansions.
mod support;
use concorde_expand::driver::{CrateInfo, ExpandInput, Expander};
use concorde_expand::syntax_glue::Syn;

fn rounds(code: &str, depth_first: bool) -> Expander {
    let (toks, src, syms) = support::lex(code);
    let mut syn = Syn::new(2).unwrap();
    let p = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
    assert!(p.errors.is_empty(), "{:?}", p.errors);
    let mut ex = Expander::new(ExpandInput {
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
    ex.opts.depth_first = depth_first;
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    ex
}

fn same(code: &str) -> usize {
    let (a, b) = (rounds(code, true), rounds(code, false));
    let t = |e: &Expander| (e.toks.kind.clone(), e.toks.flags.clone(), e.toks.lo.clone(), e.toks.aux.clone());
    assert_eq!(t(&a), t(&b), "tokens");
    assert_eq!(a.toks.ctx, b.toks.ctx, "token contexts");
    assert_eq!(a.hyg.ctx, b.hyg.ctx, "contexts");
    assert_eq!(a.hyg.expn, b.hyg.expn, "expansion data");
    let x = |e: &Expander| -> Vec<_> {
        e.expansions.iter().map(|x| (x.node, x.macro_id, x.lo, x.hi, x.root, x.arm, x.ctx_base, x.args)).collect()
    };
    assert_eq!(x(&a), x(&b), "expansions");
    assert_eq!(a.arena.head, b.arena.head, "arena");
    assert_eq!(a.arena.parent, b.arena.parent, "arena parents");
    let d = |e: &Expander| e.diags.iter().map(|d| (d.node, d.msg.clone())).collect::<Vec<_>>();
    assert_eq!(d(&a), d(&b), "diagnostics");
    a.expansions.len()
}

/// Chains (a `tt`-muncher), a fan-out, `$crate` paths, a macro with no context classes at every depth (an empty
/// transcriber takes no contexts: its base is the context count at its turn), and a chained call no arm matches.
#[test]
fn depth_first_equals_the_waves() {
    let code = r#"
macro_rules! nothing { ($($t:tt)*) => {}; }
macro_rules! leaf { ($n:ident) => { struct $n; nothing!($n); }; }
macro_rules! munch {
    () => { nothing!(); };
    ($x:ident $($rest:ident)*) => { leaf!($x); nothing!(); $crate::munch!($($rest)*); };
}
macro_rules! fan { ($($x:ident)*) => { $( munch!($x); )* nothing!(); }; }
macro_rules! strict { (ok) => { fn strict_ok() {} }; }
macro_rules! bad { () => { strict!(not ok); nothing!(); }; }
munch!(A B C D E F G H I J);
fan!(K L M N);
nothing!();
bad!();
munch!(P Q);
"#;
    assert!(same(code) > 40);
}

/// Enough calls for the pool (lanes of several workers, a call's chain on whichever took it).
#[test]
fn depth_first_on_the_pool_equals_the_waves() {
    let mut code = String::from(
        "macro_rules! nothing { ($($t:tt)*) => {}; }\n\
         macro_rules! leaf { ($n:ident) => { struct $n; nothing!($n); }; }\n\
         macro_rules! munch { () => { nothing!(); }; \
         ($x:ident $($rest:ident)*) => { leaf!($x); $crate::munch!($($rest)*); }; }\n",
    );
    for i in 0..150 {
        let names: Vec<String> = (0..(i % 9)).map(|k| format!("S{i}_{k}")).collect();
        code += &format!("munch!({});\n", names.join(" "));
    }
    assert!(same(&code) > 600);
}
