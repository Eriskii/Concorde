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

/// Multi-crate helper: lex and parse two crate roots (`c0` with no deps, `c1` depending on `c0`).
fn two_crates(name0: &str, code0: &str, name1: &str, code1: &str) -> (Expander, Syn) {
    let mut bytes = code0.as_bytes().to_vec();
    let split = bytes.len() as u32;
    bytes.extend_from_slice(code1.as_bytes());
    let fs = [0u32, split, bytes.len() as u32];
    let out = concorde_lex::cpu::CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
    let toks = concorde_expand::tok::Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    let syms = concorde_expand::tok::Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
    let f1_tok = out.file_token_start[1];
    let mut syn = Syn::new(2).unwrap();
    let p = syn.parse(&toks, 0, toks.len(), &[0, f1_tok]).unwrap();
    assert!(p.errors.is_empty(), "{:?}", p.errors);
    let arena = p.arena.into_arena();
    let root1 = arena.end(0) as u32;
    let ex = Expander::new(ExpandInput {
        toks,
        src: concorde_expand::tok::Source::new(bytes),
        syms,
        arena,
        crates: vec![
            CrateInfo {
                name: name0.into(),
                edition: 2021,
                root: 0,
                cfg: Default::default(),
                env: vec![],
                deps: vec![],
            },
            CrateInfo {
                name: name1.into(),
                edition: 2021,
                root: root1,
                cfg: Default::default(),
                env: vec![],
                deps: vec![(name0.into(), 0)],
            },
        ],
    });
    (ex, syn)
}

/// Cross-crate module `use powerfmt::smart_display::{self, ..};` followed by `smart_display::padded_width_of!(..)`
/// resolves into `powerfmt`'s `pub use __not_public_at_root__padded_width_of as padded_width_of;` (regression: `c64_time`).
#[test]
fn cross_crate_use_self_module_macro() {
    let powerfmt = r#"
        pub mod smart_display {
            pub struct Metadata;
            #[macro_export]
            macro_rules! __not_public_at_root__padded_width_of {
                ($x:expr) => { $x + 1 };
            }
            pub use __not_public_at_root__padded_width_of as padded_width_of;
        }
    "#;
    let time = r#"
        use powerfmt::smart_display::{self, Metadata};
        pub fn width() -> usize {
            let _ = Metadata;
            smart_display::padded_width_of!(41)
        }
    "#;
    let (mut ex, mut syn) = two_crates("powerfmt", powerfmt, "time", time);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let root1 = ex.crates[1].root;
    let leaves = ex.body_leaves(root1);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 1, "expected smart_display::padded_width_of! to expand; diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "unexpected failures: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "unexpected diagnostics: {:?}", ex.diags);
}

/// A `macro_rules!` expansion emitting a function-like proc macro (`paste::paste! { struct $name; }`) must NOT expand
/// the proc-macro stub as a chained `macro_rules!` in DFS or wave mode (regression: `p07_paste`).
#[test]
fn macro_rules_chain_defers_proc_macro_stub() {
    use concorde_expand::procmacro::{BANG, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, tag};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    struct PasteHost(Arc<AtomicUsize>);
    impl PmHost for PasteHost {
        fn expand(
            &mut self,
            _index: u32,
            globals: [PmSpan; 3],
            _attr: Option<&[PmTok]>,
            _input: &[PmTok],
            _cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            self.0.fetch_add(1, Ordering::Relaxed);
            let span = globals[1];
            Ok(PmOut {
                tokens: Ok(vec![
                    PmTok { tag: tag::IDENT, text: "struct".into(), span, ..Default::default() },
                    PmTok { tag: tag::IDENT, text: "Point".into(), span, ..Default::default() },
                    PmTok { tag: tag::OP, text: ";".into(), span, ..Default::default() },
                ]),
                diags: vec![],
            })
        }
    }

    let paste_stub = "#[macro_export] macro_rules! paste { ($($t:tt)*) => {} }";
    let user = r#"
        macro_rules! make_getters {
            ($name:ident) => {
                paste::paste! { struct $name; }
            };
        }
        make_getters!(Point);
    "#;
    for depth_first in [true, false] {
        let calls = Arc::new(AtomicUsize::new(0));
        let (mut ex, mut syn) = two_crates("paste", paste_stub, "user", user);
        ex.opts.depth_first = depth_first;
        let mut crates = concorde_cpu::FxMap::default();
        crates.insert(0u16, vec![PmDecl { name: "paste".into(), kind: BANG, index: 0, attrs: vec![] }]);
        ex.pm_setup(Arc::new(Mutex::new(Box::new(PasteHost(calls.clone())))), crates);
        ex.start();
        ex.run(&mut syn, 16).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1, "depth_first={depth_first}: proc-macro host must run paste!");
        let has_point = (0..ex.arena.len()).any(|i| {
            ex.arena.kind(i) == concorde_expand::arena::k::STRUCT && ex.sym_text(ex.arena.payload[i]) == "Point"
        });
        assert!(has_point, "depth_first={depth_first}: struct Point must be present in the expanded arena");
    }
}

/// Sibling modules defining same-named non-`#[macro_use]` helper macros (`serde_with`'s
/// `de::impls::macros::foreach_map` vs `ser::impls::macros::foreach_map`) must resolve to the
/// nearest enclosing module's macro (and honor explicit module path segments) rather than blindly
/// picking the first definition in the crate.
#[test]
fn same_name_macros_in_sibling_modules() {
    let code = r#"
        mod de {
            pub mod impls {
                use self::macros::*;
                mod macros {
                    macro_rules! foreach_map {
                        ($m:ident) => { $m!(FromDe, extra); };
                    }
                    pub(crate) use foreach_map;
                }
                macro_rules! make_de { ($name:ident, extra) => { struct $name; }; }
                foreach_map!(make_de);
            }
        }
        mod ser {
            pub mod impls {
                use self::macros::*;
                mod macros {
                    macro_rules! foreach_map {
                        ($m:ident) => { $m!(FromSer); };
                    }
                    pub(crate) use foreach_map;
                }
                macro_rules! make_ser { ($name:ident) => { struct $name; }; }
                foreach_map!(make_ser);
            }
            pub mod dup {
                use super::impls::macros::foreach_map;
                macro_rules! make_dup { ($name:ident) => { struct DupSer; }; }
                foreach_map!(make_dup);
            }
        }
    "#;
    let ex = rounds(code, true);
    assert!(ex.diags.is_empty(), "unexpected diagnostics: {:?}", ex.diags);
    let has = |name: &str| {
        (0..ex.arena.len())
            .any(|i| ex.arena.kind(i) == concorde_expand::arena::k::STRUCT && ex.sym_text(ex.arena.payload[i]) == name)
    };
    assert!(has("FromDe"), "de::impls should expand de's foreach_map");
    assert!(has("FromSer"), "ser::impls should expand ser's foreach_map");
    assert!(has("DupSer"), "ser::dup should expand ser's foreach_map");
}

/// Local module re-exports of cross-crate macro aliases (`bevy_utils`: `pub mod cfg { pub(crate) use
/// bevy_platform::cfg::*; pub use bevy_platform::cfg::{alloc, std}; }`, then `cfg::alloc!` and `cfg::arc!`)
/// must resolve through both plain and glob `use` imports in the named module.
#[test]
fn local_module_reexported_macro_aliases() {
    let platform = r#"
        #[macro_export]
        macro_rules! enabled { ($($p:tt)*) => { $($p)* }; }
        #[macro_export]
        macro_rules! define_alias {
            ($p:ident) => { pub use $crate::enabled as $p; };
        }
        pub mod cfg {
            define_alias!(alloc);
            define_alias!(arc);
        }
    "#;
    let utils = r#"
        pub mod cfg {
            pub(crate) use platform::cfg::*;
            pub use platform::cfg::alloc;
        }
        cfg::alloc! {
            struct FromPlain;
        }
        cfg::arc! {
            struct FromGlob;
        }
        mod sub {
            use crate::cfg;
            cfg::alloc! {
                struct FromSubPlain;
            }
            cfg::arc! {
                struct FromSubGlob;
            }
        }
    "#;
    let (mut ex, mut syn) = two_crates("platform", platform, "utils", utils);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    assert!(ex.diags.is_empty(), "unexpected diagnostics: {:?}", ex.diags);
    let has = |name: &str| {
        (0..ex.arena.len())
            .any(|i| ex.arena.kind(i) == concorde_expand::arena::k::STRUCT && ex.sym_text(ex.arena.payload[i]) == name)
    };
    assert!(has("FromPlain"), "cfg::alloc! must resolve through plain use in mod cfg");
    assert!(has("FromGlob"), "cfg::arc! must resolve through glob use in mod cfg");
    assert!(has("FromSubPlain"), "sub::cfg::alloc! must resolve through plain use in mod cfg");
    assert!(has("FromSubGlob"), "sub::cfg::arc! must resolve through glob use in mod cfg");
}

/// Proc-macro output tokens carry synthesized `EXT_BASE` byte offsets whose real source span is recorded in
/// `ProcMacros::ext_pos`: `file!()`, `line!()`, and `column!()` inside macros emitted by a proc macro (e.g.
/// `#[tracing::instrument]` emitting `debug!(...)` -> `concat!(file!(), ":", line!())`) must locate the span
/// instead of failing with `"no source position"`.
#[test]
fn locate_proc_macro_output_file_and_line() {
    use concorde_expand::procmacro::{BANG, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok, tag};
    use std::sync::{Arc, Mutex};

    struct EmitLocHost;
    impl PmHost for EmitLocHost {
        fn expand(
            &mut self,
            _index: u32,
            globals: [PmSpan; 3],
            _attr: Option<&[PmTok]>,
            _input: &[PmTok],
            _cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            let span = globals[1];
            Ok(PmOut {
                tokens: Ok(vec![
                    PmTok { tag: tag::IDENT, text: "const".into(), span, ..Default::default() },
                    PmTok { tag: tag::IDENT, text: "LINE".into(), span, ..Default::default() },
                    PmTok { tag: tag::OP, text: ":".into(), span, ..Default::default() },
                    PmTok { tag: tag::IDENT, text: "u32".into(), span, ..Default::default() },
                    PmTok { tag: tag::OP, text: "=".into(), span, ..Default::default() },
                    PmTok { tag: tag::IDENT, text: "line".into(), span, ..Default::default() },
                    PmTok { tag: tag::OP, text: "!".into(), span, ..Default::default() },
                    PmTok {
                        tag: tag::OPEN,
                        kind: concorde_expand::procmacro::delim::PAREN,
                        span,
                        ..Default::default()
                    },
                    PmTok {
                        tag: tag::CLOSE,
                        kind: concorde_expand::procmacro::delim::PAREN,
                        span,
                        ..Default::default()
                    },
                    PmTok { tag: tag::OP, text: ";".into(), span, ..Default::default() },
                ]),
                diags: vec![],
            })
        }
    }

    let stub = r#"
        #[rustc_builtin_macro]
        #[macro_export]
        macro_rules! line { () => {} }
        #[macro_export]
        macro_rules! emit_loc { ($($t:tt)*) => {} }
    "#;
    let user = "\n\nemit_loc!();\n";
    let (mut ex, mut syn) = two_crates("pm", stub, "user", user);
    ex.files = vec![
        concorde_expand::driver::FileMeta { path: "pm.rs".into(), start: 0 },
        concorde_expand::driver::FileMeta { path: "user.rs".into(), start: stub.len() as u32 },
    ];
    let mut crates = concorde_cpu::FxMap::default();
    crates.insert(0u16, vec![PmDecl { name: "emit_loc".into(), kind: BANG, index: 0, attrs: vec![] }]);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(EmitLocHost))), crates);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == concorde_syntax::ast::CONST_INIT && ex.dead[i] == 0)
        .map(|i| i as u32)
        .collect();
    assert_eq!(leaves.len(), 1, "expected 1 CONST_INIT leaf emitted by proc macro");
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 1, "expected line!() in proc-macro output to expand; diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "unexpected failures: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "unexpected diagnostics: {:?}", ex.diags);
}
