//! The item rounds' `macro_rules!` calls and the calls their outputs end with, expanded depth first (`driver/dfs.rs`),
//! must give exactly what the waves give: tokens, hygiene contexts and expansions.
mod support;
use concorde_expand::driver::{CrateInfo, ExpandInput, Expander};
use concorde_expand::syntax_glue::Syn;

fn single_crate(name: &str, edition: u16, code: &str) -> (Expander, Syn) {
    let (toks, src, syms) = support::lex(code);
    let mut syn = Syn::new(2).unwrap();
    let p = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
    assert!(p.errors.is_empty(), "{:?}", p.errors);
    let ex = Expander::new(ExpandInput {
        toks,
        src,
        syms,
        arena: p.arena.into_arena(),
        crates: vec![CrateInfo { name: name.into(), edition, root: 0, cfg: Default::default(), env: vec![], deps: vec![] }],
    });
    (ex, syn)
}

fn multi_crate(files: &[&str], crates: &[(&str, u16, usize, &[(&str, u16)])]) -> (Expander, Syn, Vec<u32>) {
    let mut bytes = Vec::new();
    let mut fs = vec![0u32];
    for f in files {
        bytes.extend_from_slice(f.as_bytes());
        fs.push(bytes.len() as u32);
    }
    let out = concorde_lex::cpu::CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
    let toks = concorde_expand::tok::Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    let syms = concorde_expand::tok::Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
    let mut syn = Syn::new(2).unwrap();
    let starts: Vec<u32> = (0..files.len()).map(|i| out.file_token_start[i]).collect();
    let p = syn.parse(&toks, 0, toks.len(), &starts).unwrap();
    assert!(p.errors.is_empty(), "{:?}", p.errors);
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
        src: concorde_expand::tok::Source::new(bytes),
        syms,
        arena,
        crates: crate_infos,
    });
    (ex, syn, roots)
}

fn has_struct(ex: &Expander, name: &str) -> bool {
    (0..ex.arena.len())
        .any(|i| ex.arena.kind(i) == concorde_expand::arena::k::STRUCT && ex.sym_text(ex.arena.payload[i]) == name)
}

fn fn_body_leaves(ex: &Expander) -> Vec<u32> {
    (0..ex.arena.len())
        .filter(|&i| ex.arena.kind(i) == concorde_syntax::ast::FN_BODY && ex.dead[i] == 0)
        .map(|i| i as u32)
        .collect()
}

fn rounds(code: &str, depth_first: bool) -> Expander {
    let (mut ex, mut syn) = single_crate("t", 2024, code);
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
    let (ex, syn, _) = multi_crate(&[code0, code1], &[(name0, 2021, 0, &[]), (name1, 2021, 1, &[(name0, 0)])]);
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
        assert!(has_struct(&ex, "Point"), "depth_first={depth_first}: struct Point must be present in the expanded arena");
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
    assert!(has_struct(&ex, "FromDe"), "de::impls should expand de's foreach_map");
    assert!(has_struct(&ex, "FromSer"), "ser::impls should expand ser's foreach_map");
    assert!(has_struct(&ex, "DupSer"), "ser::dup should expand ser's foreach_map");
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
    assert!(has_struct(&ex, "FromPlain"), "cfg::alloc! must resolve through plain use in mod cfg");
    assert!(has_struct(&ex, "FromGlob"), "cfg::arc! must resolve through glob use in mod cfg");
    assert!(has_struct(&ex, "FromSubPlain"), "sub::cfg::alloc! must resolve through plain use in mod cfg");
    assert!(has_struct(&ex, "FromSubGlob"), "sub::cfg::arc! must resolve through glob use in mod cfg");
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

/// Expands all 12 `half-2.7.1/src/binary16/arch/aarch64.rs` `asm!` blocks and verifies exact 32-bit AArch64 machine
/// encodings, register assignments, and clean AST parsing of the emitted `__concorde_asm_id` blocks.
#[test]
fn inline_asm_assembles_all_half_aarch64_blocks() {
    use concorde_expand::builtins::asm::{AsmIn, AsmOut, AsmRegClass};

    let code = r#"
#[rustc_builtin_macro]
macro_rules! asm { () => {} }

fn f1(i: u16) -> f32 {
    let result: f32;
    unsafe { asm!("fcvt {0:s}, {1:h}", out(vreg) result, in(vreg) i, options(pure, nomem, nostack, preserves_flags)); }
    result
}
fn f2(i: u16) -> f64 {
    let result: f64;
    unsafe { asm!("fcvt {0:d}, {1:h}", out(vreg) result, in(vreg) i, options(pure, nomem, nostack, preserves_flags)); }
    result
}
fn f3(f: f32) -> u16 {
    let result: u16;
    unsafe { asm!("fcvt {0:h}, {1:s}", out(vreg) result, in(vreg) f, options(pure, nomem, nostack, preserves_flags)); }
    result
}
fn f4(f: f64) -> u16 {
    let result: u16;
    unsafe { asm!("fcvt {0:h}, {1:d}", out(vreg) result, in(vreg) f, options(pure, nomem, nostack, preserves_flags)); }
    result
}
fn f5(vec: u64) -> u128 {
    let result: u128;
    unsafe { asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) result, in(vreg) vec, options(pure, nomem, nostack, preserves_flags)); }
    result
}
fn f6(vec: u128) -> u64 {
    let result: u64;
    unsafe { asm!("fcvtn {0:v}.4h, {1:v}.4s", out(vreg) result, in(vreg) vec, options(pure, nomem, nostack, preserves_flags)); }
    result
}
fn f7(vec: u64) -> (u128, u128) {
    let low: u128;
    let high: u128;
    unsafe {
        asm!(
            "fcvtl {2:v}.4s, {3:v}.4h",
            "fcvtl {0:v}.2d, {2:v}.2s",
            "fcvtl2 {1:v}.2d, {2:v}.4s",
            lateout(vreg) low,
            lateout(vreg) high,
            out(vreg) _,
            in(vreg) vec,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    (low, high)
}
fn f8(low: u128, high: u128) -> u64 {
    let result: u64;
    unsafe {
        asm!(
            "fcvtn {1:v}.2s, {2:v}.2d",
            "fcvtn2 {1:v}.4s, {3:v}.2d",
            "fcvtn {0:v}.4h, {1:v}.4s",
            lateout(vreg) result,
            out(vreg) _,
            in(vreg) low,
            in(vreg) high,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    result
}
fn f9(a: u16, b: u16) -> u16 {
    let result: u16;
    unsafe { asm!("fadd {0:h}, {1:h}, {2:h}", out(vreg) result, in(vreg) a, in(vreg) b, options(pure, nomem, nostack, preserves_flags)); }
    result
}
fn f10(a: u16, b: u16) -> u16 {
    let result: u16;
    unsafe { asm!("fsub {0:h}, {1:h}, {2:h}", out(vreg) result, in(vreg) a, in(vreg) b, options(pure, nomem, nostack, preserves_flags)); }
    result
}
fn f11(a: u16, b: u16) -> u16 {
    let result: u16;
    unsafe { asm!("fmul {0:h}, {1:h}, {2:h}", out(vreg) result, in(vreg) a, in(vreg) b, options(pure, nomem, nostack, preserves_flags)); }
    result
}
fn f12(a: u16, b: u16) -> u16 {
    let result: u16;
    unsafe { asm!("fdiv {0:h}, {1:h}, {2:h}", out(vreg) result, in(vreg) a, in(vreg) b, options(pure, nomem, nostack, preserves_flags)); }
    result
}
"#;
    let (mut ex, mut syn) = single_crate("half_asm_test", 2021, code);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = fn_body_leaves(&ex);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 12);
    assert_eq!(bs.failed, 0, "diags: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "syntax_errors: {:?}", ex.syntax_errors);
    assert_eq!(ex.inline_asms.len(), 12);

    assert_eq!(ex.inline_asms[0].insns, vec![0x1EE2_4020]); // fcvt s0, h1
    assert_eq!(ex.inline_asms[1].insns, vec![0x1EE2_C020]); // fcvt d0, h1
    assert_eq!(ex.inline_asms[2].insns, vec![0x1E23_C020]); // fcvt h0, s1
    assert_eq!(ex.inline_asms[3].insns, vec![0x1E63_C020]); // fcvt h0, d1
    assert_eq!(ex.inline_asms[4].insns, vec![0x0E21_7820]); // fcvtl v0.4s, v1.4h
    assert_eq!(ex.inline_asms[5].insns, vec![0x0E21_6820]); // fcvtn v0.4h, v1.4s
    assert_eq!(ex.inline_asms[6].insns, vec![0x0E21_7862, 0x0E61_7840, 0x4E61_7841]);
    assert_eq!(
        ex.inline_asms[6].outputs,
        vec![
            AsmOut { class: AsmRegClass::Vreg, reg: 0, discard: false },
            AsmOut { class: AsmRegClass::Vreg, reg: 1, discard: false },
            AsmOut { class: AsmRegClass::Vreg, reg: 2, discard: true },
        ]
    );
    assert_eq!(ex.inline_asms[6].inputs, vec![AsmIn { class: AsmRegClass::Vreg, reg: 3 }]);
    assert_eq!(ex.inline_asms[7].insns, vec![0x0E61_6841, 0x4E61_6861, 0x0E21_6820]);
    assert_eq!(ex.inline_asms[8].insns, vec![0x1EE2_2820]); // fadd h0, h1, h2
    assert_eq!(ex.inline_asms[9].insns, vec![0x1EE2_3820]); // fsub h0, h1, h2
    assert_eq!(ex.inline_asms[10].insns, vec![0x1EE2_0820]); // fmul h0, h1, h2
    assert_eq!(ex.inline_asms[11].insns, vec![0x1EE2_1820]); // fdiv h0, h1, h2
}

/// Zero-operand `nop` stays a 0-token expansion (preserving `std`'s digest), `inout`/named GP operands assemble
/// cleanly, and unrecognized mnemonics report a hard error instead of silently succeeding.
#[test]
fn inline_asm_nop_inout_and_unknown_mnemonic_error() {
    use concorde_expand::builtins::asm::{AsmIn, AsmOut, AsmRegClass};

    let code = r#"
#[rustc_builtin_macro]
macro_rules! asm { () => {} }

fn hint_nop() {
    unsafe { asm!("nop", options(nomem, nostack, preserves_flags)); }
}
fn add_inout(mut x: u64, y: u64) -> u64 {
    unsafe { asm!("add {v}, {v}, {rhs}", v = inout(reg) x, rhs = in(reg) y, options(pure, nomem, nostack)); }
    x
}
fn bad(x: u64) {
    unsafe { asm!("bogus_insn {0}", in(reg) x); }
}
"#;
    let (mut ex, mut syn) = single_crate("asm_edge_test", 2021, code);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = fn_body_leaves(&ex);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 2);
    assert_eq!(bs.failed, 1, "expected bogus_insn to fail; diags: {:?}", ex.diags);
    assert!(ex.diags.iter().any(|d| d.msg.contains("bogus_insn")), "diags: {:?}", ex.diags);
    // `hint_nop` must not record an entry; only `add_inout` records index 0.
    assert_eq!(ex.inline_asms.len(), 1);
    assert_eq!(ex.inline_asms[0].insns, vec![0x8B01_0000]); // add x0, x0, x1
    assert_eq!(
        ex.inline_asms[0].inputs,
        vec![AsmIn { class: AsmRegClass::Reg, reg: 0 }, AsmIn { class: AsmRegClass::Reg, reg: 1 }]
    );
    assert_eq!(
        ex.inline_asms[0].outputs,
        vec![AsmOut { class: AsmRegClass::Reg, reg: 0, discard: false }]
    );
}

/// Comment-only barriers (`zmij`, `constant_time_eq`), `compiler-builtins` (`fmadd`, `frintn`, `fsqrt`), and
/// `constant_time_eq` AArch64 `dit`/`sb`/`cmeq`/`and`/`shrn` + `const` operands all expand cleanly.
#[test]
fn inline_asm_barriers_libm_and_constant_time_eq() {
    let code = r#"
#[rustc_builtin_macro]
macro_rules! asm { () => {} }

fn zmij_barriers(mut p: u64, mut v: u128, mut exp: i32) {
    unsafe {
        asm!("/*{0}*/", inout(reg) p);
        asm!("/*{:v}*/", inout(vreg) v);
        asm!("/*{0:w}*/", inout(reg) exp);
        asm!("/* {0} */", inlateout(reg) p, options(pure, nomem, preserves_flags, nostack));
    }
}
fn libm_ops(mut f: f32, y: f32, z: f32, mut d: f64, dy: f64, dz: f64, mut h: u16) {
    unsafe {
        asm!("fmadd {x:s}, {x:s}, {y:s}, {z:s}", x = inout(vreg) f, y = in(vreg) y, z = in(vreg) z, options(nomem, nostack, pure));
        asm!("fmadd {x:d}, {x:d}, {y:d}, {z:d}", x = inout(vreg) d, y = in(vreg) dy, z = in(vreg) dz, options(nomem, nostack, pure));
        asm!("frintn {x:h}, {x:h}", x = inout(vreg) h, options(nomem, nostack, pure));
        asm!("frintn {x:s}, {x:s}", x = inout(vreg) f, options(nomem, nostack, pure));
        asm!("frintn {x:d}, {x:d}", x = inout(vreg) d, options(nomem, nostack, pure));
        asm!("fsqrt {x:d}, {x:d}", x = inout(vreg) d, options(nomem, nostack, pure));
    }
}
fn cteq_dit_neon(a: u128, b: u128) -> u64 {
    let mut dit: u64;
    let mut c: u128;
    let mut mask: u64;
    unsafe {
        asm!("mrs {}, dit", lateout(reg) dit, options(nomem, preserves_flags, nostack));
        asm!("msr dit, #{}", const 1, options(nostack));
        asm!("sb", options(nostack));
        asm!("cmeq {c:v}.16b, {a:v}.16b, {b:v}.16b", c = lateout(vreg) c, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, preserves_flags, nostack));
        asm!("and {c:v}.16b, {a:v}.16b, {b:v}.16b", c = lateout(vreg) c, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, preserves_flags, nostack));
        asm!("shrn {mask:v}.8b, {a:v}.8h, #{n}", mask = lateout(vreg) mask, a = in(vreg) c, n = const 4, options(pure, nomem, preserves_flags, nostack));
        asm!("msr dit, {}", in(reg) dit, options(nostack));
        asm!("mov fp, fp", in("x0") dit, options(nomem, preserves_flags, nostack));
    }
    mask
}
"#;
    let (mut ex, mut syn) = single_crate("asm_extra_test", 2021, code);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = fn_body_leaves(&ex);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 18);
    assert_eq!(bs.failed, 0, "diags: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "syntax_errors: {:?}", ex.syntax_errors);
    // 4 zmij barriers emit 0 entries; 6 libm + 8 cteq/objc2 = 14 recorded entries.
    assert_eq!(ex.inline_asms.len(), 14);
    assert_eq!(ex.inline_asms[0].insns, vec![0x1F01_0800]); // fmadd s0, s0, s1, s2
    assert_eq!(ex.inline_asms[1].insns, vec![0x1F41_0800]); // fmadd d0, d0, d1, d2
    assert_eq!(ex.inline_asms[2].insns, vec![0x1EE4_4000]); // frintn h0, h0
    assert_eq!(ex.inline_asms[3].insns, vec![0x1E24_4000]); // frintn s0, s0
    assert_eq!(ex.inline_asms[4].insns, vec![0x1E64_4000]); // frintn d0, d0
    assert_eq!(ex.inline_asms[5].insns, vec![0x1E61_C000]); // fsqrt d0, d0
    assert_eq!(ex.inline_asms[6].insns, vec![0xD53B_42A0]); // mrs x0, dit
    assert_eq!(ex.inline_asms[7].insns, vec![0xD503_415F]); // msr dit, #1
    assert_eq!(ex.inline_asms[8].insns, vec![0xD503_30FF]); // sb
    assert_eq!(ex.inline_asms[9].insns, vec![0x6E22_8C20]); // cmeq v0.16b, v1.16b, v2.16b
    assert_eq!(ex.inline_asms[10].insns, vec![0x4E22_1C20]); // and v0.16b, v1.16b, v2.16b
    assert_eq!(ex.inline_asms[11].insns, vec![0x0F0C_8420]); // shrn v0.8b, v1.8h, #4
    assert_eq!(ex.inline_asms[12].insns, vec![0xD51B_42A0]); // msr dit, x0
    assert_eq!(ex.inline_asms[13].insns, vec![0xAA1D_03FD]); // mov fp, fp (objc2 ARC marker)
}

/// Eager builtins like `objc2`'s `concat!(__sel_data!(...), '\0')` interleaved with `macro_rules!` and regular
/// builtins in body rounds must rebase subsequent pre-planned contexts in O(ops) instead of O(N^2) replanning.
#[test]
fn eager_builtins_interleaved_with_rules_never_replan() {
    let mut code = String::from(
        r#"
#[rustc_builtin_macro]
macro_rules! concat { () => {} }
#[rustc_builtin_macro]
macro_rules! stringify { () => {} }

macro_rules! sel_data {
    ($id:ident) => { concat!(stringify!($id), ":") };
}
macro_rules! wrap {
    ($v:expr) => {{ let tmp = $v; tmp }};
}
"#,
    );
    for i in 0..80 {
        code.push_str(&format!(
            "fn m{i}() -> (&'static str, &'static str, usize) {{ \
             (concat!(sel_data!(foo{i}), '\\0'), stringify!(bar{i}), wrap!({i})) }}\n"
        ));
    }
    let (mut ex, mut syn) = single_crate("eager_rebase_test", 2021, &code);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = fn_body_leaves(&ex);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    // All 240 body macro calls (80 eager concat + 80 stringify + 80 wrap) must finish in 1 planning pass (no replan!).
    assert_eq!(bs.planned_passes, 1, "expected 1 planning pass without replanning, got {}", bs.planned_passes);
    assert_eq!(bs.invocations, 240);
    assert_eq!(bs.failed, 0, "diags: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "syntax_errors: {:?}", ex.syntax_errors);
    let n_ctx = ex.hyg.ctx.len() as u32;
    assert!(ex.toks.ctx.iter().all(|&c| c < n_ctx), "rebased token context out of range");
}

/// Regression for Bevy 0.20.1 (`bevy_asset`):
/// 1. `futures_util`'s `document_select_macro!` matches `($select:item $select_biased:item)` over two braced
///    `#[macro_export] macro_rules!` items where the first is stripped by a false `#[cfg(feature = "std")]`,
///    exporting `futures_util::select_biased` cleanly.
/// 2. Explicit `use futures_util::{select_biased, FutureExt};` in `bevy_asset` (and block-local `use` overrides)
///    must shadow `crossbeam_channel::select_biased` even when `crossbeam_channel` appears earlier in `deps`,
///    while a non-macro `use crossbeam_channel::only_mod;` must not shadow `futures_util::only_mod!`.
#[test]
fn explicit_use_shadows_dep_macro_export_select_biased() {
    let crossbeam = r#"
        pub mod only_mod {
            pub const X: usize = 0;
        }
        #[macro_export]
        macro_rules! select_biased {
            (recv($r:expr) => $body:expr) => {{ let _ = $r; $body }};
        }
    "#;
    let futures_util = r#"
        pub trait FutureExt {}
        #[macro_export]
        macro_rules! only_mod {
            ($x:expr) => { $x + 10 };
        }
        macro_rules! document_select_macro {
            ($select:item) => {
                #[allow(clippy::too_long_first_doc_paragraph)]
                /// Polls multiple futures.
                $select
            };
            ($select:item $select_biased:item) => {
                document_select_macro!($select);
                #[allow(clippy::too_long_first_doc_paragraph)]
                /// Polls multiple futures in order.
                $select_biased
            };
        }
        document_select_macro! {
            #[cfg(feature = "std")]
            #[macro_export]
            macro_rules! select {
                ($($tokens:tt)*) => { 0 }
            }

            #[macro_export]
            macro_rules! select_biased {
                ($p1:ident = $e1:expr => $b1:expr, $p2:ident = $e2:expr => $b2:expr) => {{
                    let $p1 = $e1;
                    let $p2 = $e2;
                    $b1 + $b2
                }}
            }
        }
    "#;
    let bevy_asset = r#"
        mod processor {
            use futures_util::{select_biased, FutureExt};
            pub fn run() -> usize {
                let _: Option<&dyn FutureExt> = None;
                select_biased! {
                    result = 1usize => result + 10,
                    result = 2usize => result + 20
                }
            }
        }
        mod uses_crossbeam {
            use crossbeam_channel::select_biased;
            pub fn run() -> usize {
                select_biased! {
                    recv(1usize) => 7
                }
            }
        }
        mod block_override {
            use crossbeam_channel::select_biased;
            pub fn run() -> usize {
                let a = {
                    use futures_util::select_biased;
                    select_biased! {
                        result = 3usize => result,
                        result = 4usize => result
                    }
                };
                let b = select_biased! {
                    recv(5usize) => 6
                };
                a + b
            }
        }
        mod non_macro_use {
            use crossbeam_channel::only_mod;
            pub fn run() -> usize {
                let _ = only_mod::X;
                only_mod!(32)
            }
        }
    "#;
    let (mut ex, mut syn, roots) = multi_crate(
        &[crossbeam, futures_util, bevy_asset],
        &[
            ("crossbeam_channel", 2021, 0, &[]),
            ("futures_util", 2021, 1, &[]),
            // crossbeam_channel intentionally listed BEFORE futures_util, matching bevy_asset/Cargo.toml.
            ("bevy_asset", 2024, 2, &[("crossbeam_channel", 0), ("futures_util", 1)]),
        ],
    );
    let root2 = roots[2];
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    assert!(ex.diags.is_empty(), "item-round diags: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "item-round syntax errors: {:?}", ex.syntax_errors);
    // `futures_util::select` must be stripped by false `#[cfg(feature = "std")]`, while `select_biased` is exported.
    assert!(
        !ex.macros.iter().any(|m| m.crate_id == 1 && m.exported && ex.sym_text(m.name) == "select"),
        "futures_util::select must be stripped when feature = \"std\" is off"
    );
    assert!(
        ex.macros.iter().any(|m| m.crate_id == 1 && m.exported && ex.sym_text(m.name) == "select_biased"),
        "futures_util::select_biased must be exported from document_select_macro!"
    );
    let leaves = ex.body_leaves(root2);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 5, "expected 5 body macro calls to expand; diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "unexpected failures: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "unexpected diagnostics: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "unexpected syntax errors: {:?}", ex.syntax_errors);
}

/// Regression for Bevy 0.20.1 (`bevy_anti_alias::smaa::SmaaPlugin::build` / `bevy_asset::embedded_asset!`):
/// `include_bytes!` / `include_str!` / `include!` emitted from a macro defined in another crate/directory must
/// resolve relative paths against the outermost call site (`expansion_cause`), NOT the macro definition's file.
#[test]
fn include_bytes_in_macro_resolves_relative_to_callsite() {
    let tmp = std::env::temp_dir().join(format!("concorde_inc_callsite_{}", std::process::id()));
    let dep_dir = tmp.join("bevy_asset/src/io/embedded");
    let caller_dir = tmp.join("bevy_anti_alias/src/smaa");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&dep_dir).unwrap();
    std::fs::create_dir_all(&caller_dir).unwrap();
    std::fs::write(caller_dir.join("smaa.wesl"), b"shader_ok").unwrap();

    let dep = r#"
        #[rustc_builtin_macro]
        #[macro_export]
        macro_rules! include_bytes { ($path:expr) => {} }

        #[macro_export]
        macro_rules! embedded_asset {
            ($path:expr) => {{
                $crate::embedded_asset!("src", $path)
            }};
            ($src:expr, $path:expr) => {{
                let _ = $src;
                $crate::include_bytes!($path)
            }};
        }
    "#;
    let caller = r#"
        use bevy_asset::embedded_asset;
        pub fn build() -> &'static [u8; 9] {
            embedded_asset!("smaa.wesl")
        }
    "#;
    let (mut ex, mut syn) = two_crates("bevy_asset", dep, "bevy_anti_alias", caller);
    ex.files = vec![
        concorde_expand::driver::FileMeta { path: dep_dir.join("mod.rs"), start: 0 },
        concorde_expand::driver::FileMeta { path: caller_dir.join("mod.rs"), start: dep.len() as u32 },
    ];
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let root1 = ex.crates[1].root;
    let leaves = ex.body_leaves(root1);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
    assert_eq!(bs.invocations, 3, "expected 2 embedded_asset! + 1 include_bytes! expansions; diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "unexpected failures: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "unexpected diagnostics: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "unexpected syntax errors: {:?}", ex.syntax_errors);
}

/// Regression for Bevy 0.20.1 (`bevy_render::render_resource::ShaderType` -> `bevy_anti_alias::smaa`):
/// In `bevy_render::render_resource`:
/// - earlier sibling private modules (`buffer_vec`) have private `use encase::ShaderType;`
/// - `pub mod encase` has `pub use bevy_encase_derive::ShaderType; pub use encase::*;`
/// - `render_resource` re-exports `pub use self::encase::{ShaderSize, ShaderType};`
/// Resolving `use bevy_render::render_resource::ShaderType;` (and `ShaderSize` via glob) must honor module-path
/// matching, `pub use` visibility, and explicit-over-glob shadowing so `bevy_encase_derive::ShaderType` wins over
/// `encase::ShaderType`.
#[test]
fn module_reexport_explicit_shadows_glob_and_private_sibling_use() {
    let encase = r#"
        #[macro_export]
        macro_rules! ShaderType { (from_encase) => { 1 }; }
        #[macro_export]
        macro_rules! ShaderSize { () => { 2 }; }
    "#;
    let bevy_encase_derive = r#"
        #[macro_export]
        macro_rules! ShaderType { (from_bevy) => { 42 }; }
    "#;
    let bevy_render = r#"
        pub mod render_resource {
            pub mod binding_types {
                pub const SAMPLER: usize = 0;
            }
            mod buffer_vec {
                use encase::ShaderType;
                pub fn _internal() -> usize { ShaderType!(from_encase) }
            }
            pub use buffer_vec::*;
            pub mod encase {
                pub use bevy_encase_derive::ShaderType;
                pub use encase::*;
            }
            pub use self::encase::{ShaderSize, ShaderType};
        }
    "#;
    let bevy_anti_alias = r#"
        mod smaa {
            use bevy_render::render_resource::{ShaderSize, ShaderType};
            pub fn run() -> usize {
                ShaderType!(from_bevy) + ShaderSize!()
            }
        }
        mod direct_encase {
            use bevy_render::render_resource::encase::ShaderType;
            pub fn run() -> usize {
                ShaderType!(from_bevy)
            }
        }
        mod cas_glob {
            use bevy_render::{
                render_resource::{
                    binding_types::SAMPLER,
                    *,
                },
            };
            pub fn run() -> usize {
                let _ = SAMPLER;
                ShaderType!(from_bevy) + ShaderSize!()
            }
        }
    "#;
    let (mut ex, mut syn, roots) = multi_crate(
        &[encase, bevy_encase_derive, bevy_render, bevy_anti_alias],
        &[
            ("encase", 2021, 0, &[]),
            ("bevy_encase_derive", 2021, 1, &[]),
            ("bevy_render", 2024, 2, &[("encase", 0), ("bevy_encase_derive", 1)]),
            ("bevy_anti_alias", 2024, 3, &[("bevy_render", 2)]),
        ],
    );
    let r3 = roots[3];
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = ex.body_leaves(r3);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 5, "expected 5 macro expansions; diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "unexpected failures: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "unexpected diagnostics: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "unexpected syntax errors: {:?}", ex.syntax_errors);
}

#[test]
fn attr_scan_and_late_linked_submodules_keep_crate_renames() {
    use concorde_expand::driver::ModResolver;
    use concorde_expand::procmacro::{ATTR, PmDecl, PmHost, PmOut, PmServices, PmSpan, PmTok};
    use std::sync::{Arc, Mutex};

    struct NoopHost;
    impl PmHost for NoopHost {
        fn expand(
            &mut self,
            _index: u32,
            _globals: [PmSpan; 3],
            _attr: Option<&[PmTok]>,
            input: &[PmTok],
            _cx: &mut dyn PmServices,
        ) -> Result<PmOut, String> {
            Ok(PmOut { tokens: Ok(input.to_vec()), diags: vec![] })
        }
    }

    // Replicates separate-host (`opts.share = None`) where `pm.attr_names` is populated before `ex.start()`:
    // crate 0 has an attribute matching `pm.attr_names` in its root, while crate 2 (`icu_locale_core`) links a
    // 5-level external module tree whose leaves use `pub use __struct_keyword as struct_keyword;` through
    // `pub use macros::*;`, plus a preloaded `late.rs` linked by a macro-emitted `mod late;` in Round 0.
    let files = [
        // 0: crate 0 root ("core") — carries `#[make_ule]` so wave 1 `attr_scan` would previously force
        // `scan_uses_write()` before crate 2's submodule files were linked, filing them under crate 0.
        "#[make_ule]\npub struct CoreAnchor;\n",
        // 1: crate 1 root ("pm_stub") — proc-macro attribute stub.
        "#[macro_export]\nmacro_rules! make_ule { ($($t:tt)*) => {} }\n",
        // 2: crate 2 root ("icu_locale_core")
        "pub mod preferences;\nmacro_rules! emit_late { () => { pub mod late; }; }\nemit_late!();\n",
        // 3: preferences/mod.rs
        "pub mod unicode;\n",
        // 4: preferences/unicode/mod.rs
        "mod macros;\npub use macros::*;\npub mod keywords;\n",
        // 5: preferences/unicode/macros/mod.rs
        "mod struct_keyword;\npub use struct_keyword::struct_keyword;\n",
        // 6: preferences/unicode/macros/struct_keyword.rs
        "#[macro_export]\nmacro_rules! __struct_keyword { ($name:ident) => { pub struct $name; }; }\npub use __struct_keyword as struct_keyword;\n",
        // 7: preferences/unicode/keywords/mod.rs
        "mod regional_subdivision;\npub use regional_subdivision::*;\n",
        // 8: preferences/unicode/keywords/regional_subdivision.rs
        "use crate::preferences::unicode::struct_keyword;\nstruct_keyword!(RegionalSubdivision);\n",
        // 9: late.rs (preloaded, linked only after Round 0 emits `pub mod late;`)
        "#[macro_export]\nmacro_rules! __late_kw { ($name:ident) => { pub struct $name; }; }\npub use __late_kw as late_kw;\nlate_kw!(LateGenerated);\n",
    ];
    let (mut ex, mut syn, roots) = multi_crate(
        &files,
        &[
            ("core", 2024, 0, &[]),
            ("pm_stub", 2024, 1, &[]),
            ("icu_locale_core", 2024, 2, &[("core", 0), ("pm_stub", 1)]),
        ],
    );
    let mod_roots = roots;
    ex.mod_resolver = Some(ModResolver::new(move |ex, mod_node| {
        let name = ex.sym_text(ex.arena.payload[mod_node as usize]);
        match name.as_str() {
            "preferences" => Some(mod_roots[3]),
            "unicode" => Some(mod_roots[4]),
            "macros" => Some(mod_roots[5]),
            "struct_keyword" => Some(mod_roots[6]),
            "keywords" => Some(mod_roots[7]),
            "regional_subdivision" => Some(mod_roots[8]),
            "late" => Some(mod_roots[9]),
            _ => None,
        }
    }));
    let mut pm_crates = concorde_cpu::FxMap::default();
    pm_crates.insert(1u16, vec![PmDecl { name: "make_ule".into(), kind: ATTR, index: 0, attrs: vec![] }]);
    ex.pm_setup(Arc::new(Mutex::new(Box::new(NoopHost))), pm_crates);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    assert_eq!(ex.pending_calls(), 0, "all macro calls must resolve; diags: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "unexpected diagnostics: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "unexpected syntax errors: {:?}", ex.syntax_errors);
    assert!(has_struct(&ex, "RegionalSubdivision"), "RegionalSubdivision must expand from 3-hop struct_keyword!");
    assert!(has_struct(&ex, "LateGenerated"), "LateGenerated must expand from macro-linked preloaded submodule");
}

/// Regression for Bevy 0.20.1 (`sysinfo-0.39.6/src/common/mod.rs:57-117`):
/// Doc comments (`/// ...`) inside a `macro_rules!` transcriber template must be preserved (not stripped) so nested
/// macro invocations like `uid!(u32)` -> `xid!(/// doc \n Uid, u32)` still satisfy `$(#[$outer:meta])+` arms.
#[test]
fn transcriber_preserves_doc_comments_for_nested_macros() {
    let code = r#"
        macro_rules! xid {
            ($(#[$outer:meta])+ $name:ident, $type:ty $(, $trait:ty)?) => {
                $(#[$outer])+
                #[derive(Clone, Debug)]
                pub struct $name(pub $type);
            };
        }
        macro_rules! uid {
            ($type:ty $(, $trait:ty)?) => {
                xid!(
                    /// A user id wrapping a platform specific type.
                    Uid,
                    $type $(, $trait)?
                );
            };
        }
        macro_rules! gid {
            ($type:ty) => {
                xid!(
                    /// A group id wrapping a platform specific type.
                    #[derive(Copy)]
                    Gid,
                    $type
                );
            };
        }
        uid!(u32, core::str::FromStr);
        gid!(u32);
    "#;
    for depth_first in [true, false] {
        let ex = rounds(code, depth_first);
        assert_eq!(ex.pending_calls(), 0, "depth_first={depth_first}: unresolved calls; diags: {:?}", ex.diags);
        assert!(ex.diags.is_empty(), "depth_first={depth_first}: unexpected diagnostics: {:?}", ex.diags);
        assert!(ex.syntax_errors.is_empty(), "depth_first={depth_first}: unexpected syntax errors: {:?}", ex.syntax_errors);
        assert!(has_struct(&ex, "Uid"), "depth_first={depth_first}: Uid must be generated by uid! -> xid!");
        assert!(has_struct(&ex, "Gid"), "depth_first={depth_first}: Gid must be generated by gid! -> xid!");
    }
    same(code);
}

/// Regression for `b04_memoffset` (`#432`):
/// `memoffset::offset_of!` expands to `$crate::_memoffset__offset_of_impl!` -> `$crate::__priv::mem::offset_of!`,
/// where `memoffset` has `pub mod __priv { pub use core::mem; }` AND a crate-root `#[macro_export] macro_rules! offset_of!`.
/// Submodule-qualified paths (`$crate::__priv::mem::offset_of!`) must follow module-prefix re-exports (`pub use core::mem;`)
/// into `core::mem::offset_of!` instead of looping back onto `memoffset`'s own crate-root `offset_of!`.
#[test]
fn dollar_crate_submodule_reexport_does_not_self_loop_memoffset() {
    let core_src = r#"
        pub mod mem {
            pub macro offset_of($parent:ty, $field:ident) {
                42usize
            }
        }
    "#;
    let memoffset_src = r#"
        pub mod __priv {
            pub use core::mem;
        }
        #[macro_export]
        macro_rules! offset_of {
            ($parent:ty, $field:ident) => {
                $crate::_memoffset__offset_of_impl!($parent, $field)
            };
        }
        #[macro_export]
        macro_rules! _memoffset__offset_of_impl {
            ($parent:ty, $field:ident) => {
                $crate::__priv::mem::offset_of!($parent, $field)
            };
        }
    "#;
    let user_src = r#"
        use memoffset::offset_of;
        struct Header { tag: u32 }
        fn f() -> usize {
            offset_of!(Header, tag)
        }
    "#;
    let (mut ex, mut syn, roots) = multi_crate(
        &[core_src, memoffset_src, user_src],
        &[
            ("core", 2024, 0, &[]),
            ("memoffset", 2021, 1, &[("core", 0)]),
            ("user", 2024, 2, &[("core", 0), ("memoffset", 1)]),
        ],
    );
    let r2 = roots[2];
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = ex.body_leaves(r2);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 3, "offset_of! -> _impl! -> core::mem::offset_of!; diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "unexpected failures: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "unexpected diagnostics: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "unexpected syntax errors: {:?}", ex.syntax_errors);
}

/// An infinitely self-recursive body macro must stop at `expand_in_bodies`'s round cap with a diagnostic rather than
/// spinning forever.
#[test]
fn body_macro_recursion_limit_terminates() {
    let code = r#"
        macro_rules! spin {
            () => { spin!() };
        }
        fn f() { spin!(); }
    "#;
    let (mut ex, mut syn) = single_crate("t", 2024, code);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = ex.body_leaves(0);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.rounds, 512, "should cap at MAX_BODY_ROUNDS");
    assert!(
        ex.diags.iter().any(|d| d.msg.contains("recursion limit")),
        "expected recursion-limit diagnostic, got: {:?}",
        ex.diags
    );
}

/// Verifies that the sharded `ResolveCache` invalidates cleanly when a macro emits a late `use` import or
/// `macro_rules!` in a later round, and isolates block-local `use` shadowing from sibling blocks in the same module.
#[test]
fn resolve_cache_invalidates_on_late_use_and_respects_block_shadowing() {
    let dep_a = r#"
        #[macro_export]
        macro_rules! tag { (a) => { const A_OK: usize = 1; }; }
        #[macro_export]
        macro_rules! late_only { () => { const LATE_OK: usize = 2; }; }
    "#;
    let dep_b = r#"
        #[macro_export]
        macro_rules! tag { (b) => { const B_OK: usize = 3; }; }
    "#;
    let user = r#"
        macro_rules! emit_use {
            () => { use dep_a::late_only as aliased_late; };
        }
        mod m {
            emit_use!();
            // Unresolved in round 0 (caches `None` for `(m, aliased_late)`), then resolves in round 1 after
            // `emit_use!()` adds `use dep_a::late_only as aliased_late;`.
            aliased_late!();

            pub fn check_blocks() -> usize {
                let x = {
                    use dep_a::tag;
                    tag!(a);
                    A_OK
                };
                let y = {
                    use dep_b::tag;
                    tag!(b);
                    B_OK
                };
                x + y
            }
        }
    "#;
    let (mut ex, mut syn, roots) = multi_crate(
        &[dep_a, dep_b, user],
        &[
            ("dep_a", 2024, 0, &[]),
            ("dep_b", 2024, 1, &[]),
            ("user", 2024, 2, &[("dep_a", 0), ("dep_b", 1)]),
        ],
    );
    let r2 = roots[2];
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    assert!(ex.diags.is_empty(), "item diags: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "item syntax errors: {:?}", ex.syntax_errors);
    assert_eq!(ex.pending_calls(), 0, "aliased_late! must resolve once emit_use! adds the use item");
    let leaves = ex.body_leaves(r2);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 2, "both block-shadowed tag! calls must expand; diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "block-shadowed tag! calls failed: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "unexpected diagnostics: {:?}", ex.diags);
}

/// Verifies AArch64 `prfm`, `umaddl`/`umulh` multiply-accumulate instructions, and `#`-comment barriers (`zeroize`).
#[test]
fn inline_asm_prfm_umaddl_and_hash_barrier() {
    let code = r##"
#[rustc_builtin_macro]
macro_rules! asm { () => {} }

fn ops(p: *const u8, a: u32, b: u32, c: u64, x: u64, y: u64) -> (u64, u64) {
    let mut res: u64;
    let mut hi: u64;
    unsafe {
        asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly));
        asm!("prfm pldl1keep, [{0}, #64]", in(reg) p, options(nostack, readonly));
        asm!(
            "umaddl {res}, {lhs:w}, {rhs:w}, {acc}",
            res = lateout(reg) res,
            lhs = in(reg) a,
            rhs = in(reg) b,
            acc = in(reg) c,
            options(pure, nomem, nostack, preserves_flags),
        );
        asm!("umulh {hi}, {a}, {b}", hi = lateout(reg) hi, a = in(reg) x, b = in(reg) y, options(pure, nomem, nostack));
        asm!("# {}", in(reg) p, options(readonly, preserves_flags, nostack));
    }
    (res, hi)
}
"##;
    let (mut ex, mut syn) = single_crate("asm_prfm_umaddl", 2024, code);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = fn_body_leaves(&ex);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 5);
    assert_eq!(bs.failed, 0, "diags: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "syntax_errors: {:?}", ex.syntax_errors);
    // `# {}` barrier records 0 entries; 4 real instructions record 4 entries.
    assert_eq!(ex.inline_asms.len(), 4);
    assert_eq!(ex.inline_asms[0].insns, vec![0xF980_0000]); // prfm pldl1keep, [x0]
    assert_eq!(ex.inline_asms[1].insns, vec![0xF980_2000]); // prfm pldl1keep, [x0, #64]
    assert_eq!(ex.inline_asms[2].insns, vec![0x9BA2_0C20]); // umaddl x0, w1, w2, x3
    assert_eq!(ex.inline_asms[3].insns, vec![0x9BC2_7C20]); // umulh x0, x1, x2
}

/// Hardened `--test` harness: prelude-qualified `#[core::prelude::v1::test]` / `#[::core::prelude::v1::test]` /
/// `#[std::prelude::rust_2021::test]`, `#[should_panic(expected = "...",)]` (trailing comma + macro `$msg:expr`
/// invisible parens), `#[ignore = "..."]`, `#![cfg_attr(..., reexport_test_harness_main = "...")]`, and
/// attribute-macro-generated `#[test]` items.
#[test]
fn test_harness_qualified_attrs_should_panic_and_attr_macros() {
    use concorde_expand::cfg::CfgSet;
    use concorde_expand::driver::HarnessCfg;

    let user = r#"
#![cfg_attr(test, reexport_test_harness_main = "custom_main")]

macro_rules! panic_test {
    ($name:ident, $msg:expr) => {
        #[test]
        #[should_panic(expected = $msg)]
        fn $name() {}
    };
}

macro_rules! make_test {
    attr() { fn $name:ident() $body:block } => {
        #[test]
        fn $name() $body
    };
}

#[core::prelude::v1::test]
fn qual_core() {}

#[::core::prelude::v1::test]
#[should_panic(expected = "boom",)]
fn qual_leading_colons() {}

#[std::prelude::rust_2021::test]
#[ignore = "later"]
fn qual_std() -> Result<(), &'static str> { Ok(()) }

panic_test!(macro_expected, "from_macro");

mod inner {
    #[make_test]
    fn attr_generated() {}
}
"#;
    let (mut ex, mut syn, roots) = multi_crate(
        &["const _C: () = ();", "const _T: () = ();", user],
        &[("core", 2024, 0, &[]), ("test", 2024, 1, &[]), ("user", 2024, 2, &[("core", 0), ("test", 1)])],
    );
    ex.crates[2].cfg = CfgSet::from_lines(["test"]);
    let r2 = roots[2];
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    ex.expand_test_harness(&mut syn, HarnessCfg { krate: 2, abort: false }).unwrap();
    assert!(ex.syntax_errors.is_empty(), "syntax_errors: {:?}", ex.syntax_errors);
    let exp_idx = ex.exp_of[&r2] as usize;
    let exp = ex.expansions[exp_idx];
    let text = concorde_expand::print::tokens_to_string(&ex.toks, &ex.src, &ex.syms, exp.lo as usize, exp.hi as usize);
    assert!(text.contains("pub fn custom_main"), "reexport_test_harness_main via cfg_attr: {text}");
    assert!(text.contains("\"qual_core\""), "missing core::prelude::v1::test: {text}");
    assert!(text.contains("\"qual_leading_colons\""), "missing ::core::prelude::v1::test: {text}");
    assert!(text.contains("YesWithMessage (\"boom\")") || text.contains("YesWithMessage(\"boom\")"), "trailing comma should_panic: {text}");
    assert!(text.contains("\"qual_std\""), "missing std::prelude::rust_2021::test: {text}");
    assert!(text.contains("Some (\"later\")") || text.contains("Some(\"later\")"), "ignore_message: {text}");
    assert!(text.contains("\"macro_expected\""), "missing macro_expected: {text}");
    assert!(
        text.contains("YesWithMessage (\"from_macro\")") || text.contains("YesWithMessage(\"from_macro\")"),
        "macro $msg:expr invis parens should_panic: {text}"
    );
    assert!(text.contains("\"inner::attr_generated\""), "missing attr-macro test: {text}");
}

/// Regression for `regex-syntax`: a private `macro_rules! assert_eq` inside `ast::parse::tests` must NOT leak into
/// sibling test modules (`hir::literal::tests`, `hir::tests`, or top-level `mod tests`) via `use super::*;` /
/// `use self::*;` glob resolution; those modules must resolve `assert_eq!` to the exported prelude macro.
#[test]
fn private_submodule_macro_does_not_leak_via_super_glob() {
    let std_crate = r#"
#[macro_export]
macro_rules! assert_eq {
    ($l:expr, $r:expr $(,)?) => { let _ = ($l, $r); };
}
"#;
    let user = r#"
mod ast {
    mod parse {
        mod tests {
            macro_rules! assert_eq {
                ($l:expr, $r:expr) => { let _ = ($l == $r); };
            }
            pub fn local_ok() {
                assert_eq!(1, 1);
            }
        }
    }
}
mod hir {
    mod literal {
        mod tests {
            use super::*;
            pub fn sibling_trailing_comma() {
                assert_eq!(1, 1,);
            }
        }
    }
    mod tests {
        use self::*;
        pub fn same_leaf_mod_name() {
            assert_eq!(2, 2,);
        }
    }
}
mod tests {
    use super::*;
    pub fn top_level_super_crate_root() {
        assert_eq!(3, 3,);
    }
}
"#;
    let (mut ex, mut syn, roots) = multi_crate(
        &[std_crate, user],
        &[("std", 2024, 0, &[]), ("user", 2024, 1, &[("std", 0)])],
    );
    let r1 = roots[1];
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = ex.body_leaves(r1);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 4, "all 4 assert_eq! calls must expand; diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "unexpected failures: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "unexpected diagnostics: {:?}", ex.diags);
}

/// Verifies Linux / bare-metal AArch64 inline `asm!` (`svc #0` with bridged `in("x8")`, `mrs`/`msr tpidr_el0`,
/// `mrs currentel`, `clrex`, `csdb`, `hint`, `udf`) and raw-string `cfg!` predicates (`target_os = r"linux"`).
#[test]
fn inline_asm_linux_svc_x8_bridge_sysregs_and_raw_cfg() {
    use concorde_expand::builtins::asm::{AsmIn, AsmOut, AsmRegClass};
    use concorde_expand::cfg::CfgSet;

    let code = r##"
#[rustc_builtin_macro]
macro_rules! asm { () => {} }
#[rustc_builtin_macro]
macro_rules! naked_asm { () => {} }
#[rustc_builtin_macro]
macro_rules! cfg { () => {} }

fn naked_stub() -> u64 {
    naked_asm!("ret")
}

fn linux_ops(nr: u64, status: u64, mut a0: u64) -> (u64, u64, bool) {
    let mut tp: u64;
    let mut el: u64;
    let mut ret: u64;
    unsafe {
        asm!("svc #0", in("x8") nr, inout("x0") a0 => ret, options(nostack));
        asm!("mrs {}, tpidr_el0", out(reg) tp, options(nomem, nostack, preserves_flags));
        asm!("msr tpidr_el0, {}", in(reg) tp, options(nomem, nostack, preserves_flags));
        asm!("clrex; csdb; hint #20; udf #1", options(nostack));
        asm!("mrs {}, currentel", out(reg) el, options(nomem, nostack, preserves_flags));
        asm!("svc #0", in("x8") 93u64, in("x0") status, options(noreturn, nostack));
    }
    (ret + tp, el, cfg!(target_os = r"linux"))
}
"##;
    let (mut ex, mut syn) = single_crate("linux_asm_test", 2024, code);
    ex.crates[0].cfg = CfgSet::from_lines(["target_os=\"linux\"", "target_arch=\"aarch64\""]);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = fn_body_leaves(&ex);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 8, "6 asm! + 1 naked_asm! + 1 cfg!; diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "diags: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "syntax_errors: {:?}", ex.syntax_errors);
    assert_eq!(ex.inline_asms.len(), 6);
    assert_eq!(ex.inline_asms[0].insns, vec![0xAA01_03E8, 0xD400_0001]); // mov x8, x1; svc #0
    assert_eq!(
        ex.inline_asms[0].inputs,
        vec![AsmIn { class: AsmRegClass::Reg, reg: 1 }, AsmIn { class: AsmRegClass::Reg, reg: 0 }]
    );
    assert_eq!(ex.inline_asms[0].outputs, vec![AsmOut { class: AsmRegClass::Reg, reg: 0, discard: false }]);
    assert_eq!(ex.inline_asms[1].insns, vec![0xD53B_D040]); // mrs x0, tpidr_el0
    assert_eq!(ex.inline_asms[2].insns, vec![0xD51B_D040]); // msr tpidr_el0, x0
    assert_eq!(ex.inline_asms[3].insns, vec![0xD503_3F5F, 0xD503_229F, 0xD503_229F, 0x0000_0001]);
    assert_eq!(ex.inline_asms[4].insns, vec![0xD538_4240]); // mrs x0, currentel
    assert_eq!(ex.inline_asms[5].insns, vec![0xAA01_03E8, 0xD400_0001]); // mov x8, x1; svc #0 (noreturn)
    assert!(ex.inline_asms[5].noreturn);
}

/// Verifies `x86_64` inline `asm!` expands cleanly across instructions (`pause`, `nop`, `lfence`/`mfence`/`sfence`,
/// `cpuid`, `xgetbv`, `rdtsc`, Linux `syscall`, `ud2` noreturn, and separate-output `inout(reg) a => b`) when
/// `target_arch="x86_64"` is active, without recording ARM64 `InlineAsm` entries.
#[test]
fn inline_asm_x86_64_typecheck_expansion() {
    use concorde_expand::cfg::CfgSet;

    let code = r##"
#[rustc_builtin_macro]
macro_rules! asm { () => {} }

fn x86_ops(leaf: u32, xcr: u32, nr: usize, fd: usize, buf: *const u8, len: usize) -> (u32, u32, u32, u64, isize, usize) {
    let mut eax = leaf;
    let mut ecx: u32;
    let mut edx: u32;
    let mut xlo: u32;
    let mut xhi: u32;
    let mut tlo: u32;
    let mut thi: u32;
    let mut ret: isize;
    let mut copied: usize;
    unsafe {
        asm!("pause", options(nomem, nostack, preserves_flags));
        asm!("nop; lfence; mfence; sfence", options(nostack));
        asm!(
            "cpuid",
            inout("eax") eax,
            lateout("ecx") ecx,
            lateout("edx") edx,
            options(nomem, nostack, preserves_flags),
        );
        asm!(
            "xgetbv",
            in("ecx") xcr,
            out("eax") xlo,
            out("edx") xhi,
            options(nomem, nostack, preserves_flags),
        );
        asm!(
            "rdtsc",
            out("eax") tlo,
            out("edx") thi,
            options(nomem, nostack, preserves_flags),
        );
        asm!(
            "syscall",
            in("rax") nr,
            in("rdi") fd,
            in("rsi") buf,
            in("rdx") len,
            lateout("rax") ret,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
        asm!("/* {0} */", inout(reg) len => copied, options(nomem, nostack, preserves_flags));
    }
    (eax, ecx, edx, ((xhi as u64) << 32) | (xlo as u64) | (tlo as u64) | (thi as u64), ret, copied)
}

fn x86_trap() -> ! {
    unsafe { asm!("ud2", options(noreturn, nomem, nostack)) }
}
"##;
    let (mut ex, mut syn) = single_crate("x86_asm_test", 2024, code);
    ex.crates[0].cfg = CfgSet::from_lines(["target_arch=\"x86_64\"", "target_os=\"linux\""]);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = fn_body_leaves(&ex);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 8, "diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "diags: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "syntax_errors: {:?}", ex.syntax_errors);
    assert!(ex.inline_asms.is_empty(), "x86_64 expansion must not record ARM64 entries");
    let exp_text = |e: &concorde_expand::driver::Exp| {
        if e.root == concorde_expand::arena::NONE {
            String::new()
        } else {
            let r = e.root as usize;
            concorde_expand::print::tokens_to_string(
                &ex.toks,
                &ex.src,
                &ex.syms,
                ex.arena.tok_lo[r] as usize,
                ex.arena.tok_hi[r] as usize,
            )
        }
    };
    let texts: Vec<String> = ex.expansions.iter().map(exp_text).collect();
    assert!(texts.iter().any(|t| t.contains("loop")), "noreturn ud2 must emit `loop {{}}`: {texts:?}");
    assert!(texts.iter().all(|t| !t.contains("__concorde_asm_id")), "x86_64 must not emit ARM64 marker: {texts:?}");
}

/// Verifies `ExpandOptions::target_x86_64` enables x86_64 `asm!` expansion without crate cfg, and pure optimization /
/// fence barriers (`""`, `"/* {0} */"`, `"# {}"`, `nop`, `pause`, `rep nop`, `lfence`/`mfence`/`sfence`, `concat!`)
/// NEVER clobber single-variable `inout(reg) p` operands with `MaybeUninit::uninit()`.
#[test]
fn inline_asm_x86_64_barriers_preserve_inout_and_respect_target_opt() {
    let code = r##"
#[rustc_builtin_macro]
macro_rules! asm { () => {} }
#[rustc_builtin_macro]
macro_rules! concat { () => {} }

fn barriers(mut p: usize, ptr: *const u8) -> usize {
    unsafe {
        asm!("", inout(reg) p, options(preserves_flags, nostack));
        asm!("/* {0} */", inout(reg) p, options(preserves_flags, nostack));
        asm!("/* {0} */", inlateout(reg) p, options(pure, nomem, preserves_flags, nostack));
        asm!("# {}", in(reg) ptr, options(readonly, preserves_flags, nostack));
        asm!("nop", options(nomem, nostack, preserves_flags));
        asm!("pause", options(nomem, nostack, preserves_flags));
        asm!("rep nop; lfence; mfence; sfence", options(nostack));
        asm!(concat!("nop\n", "pause"), inout(reg) p, options(nomem, nostack, preserves_flags));
    }
    p
}
"##;
    let (mut ex, mut syn) = single_crate("x86_barriers", 2024, code);
    ex.opts.target_x86_64 = true;
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = fn_body_leaves(&ex);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 8, "diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "diags: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "syntax_errors: {:?}", ex.syntax_errors);
    assert!(ex.inline_asms.is_empty(), "x86_64 barriers must not record ARM64 entries");
    let mut non_empty = 0usize;
    for e in &ex.expansions {
        let text = if e.root == concorde_expand::arena::NONE {
            String::new()
        } else {
            let r = e.root as usize;
            concorde_expand::print::tokens_to_string(
                &ex.toks,
                &ex.src,
                &ex.syms,
                ex.arena.tok_lo[r] as usize,
                ex.arena.tok_hi[r] as usize,
            )
        };
        assert!(!text.contains("MaybeUninit"), "pure x86_64 barrier must NOT clobber inout variable: {text}");
        assert!(!text.contains("__concorde_asm_id"), "x86_64 barrier must not emit ARM64 marker: {text}");
        if !text.trim().is_empty() {
            non_empty += 1;
            assert!(text.contains("let"), "input-bearing x86_64 barrier should evaluate inputs: {text}");
        }
    }
    assert_eq!(non_empty, 5, "5 input-bearing barriers emit `let _ = (&(...),);`, 3 zero-operand barriers emit 0 tokens");
}

/// Regression for `brotli-decompressor` / `alloc-no-stdlib` (`define_allocator_memory_pool!`): an expression-position
/// `macro_rules!` arm ending with a single trailing `;` (e.g. `[$default; $size];`) strips that `;` before parsing as
/// `ENTRY_EXPR`, matching rustc.
#[test]
fn expr_macro_trailing_semicolon_strips_cleanly() {
    let code = r#"
macro_rules! define_allocator_memory_pool {
    ($freelist_size:tt, $T:ty, [$default_value:expr; $heap_size:expr], stack) => {
        [$default_value; $heap_size];
    };
}

macro_rules! expr_semi {
    ($e:expr) => { $e; };
}

const POOL: [u8; 4] = define_allocator_memory_pool!(4, u8, [0; 4], stack);

fn use_pool() -> usize {
    let mut stack_u8_buffer = define_allocator_memory_pool!(4096, u8, [0; 16 * 1024], stack);
    let x = expr_semi!(1 + 2);
    stack_u8_buffer[0] = x as u8;
    stack_u8_buffer.len() + POOL.len()
}
"#;
    let (mut ex, mut syn) = single_crate("expr_semi_test", 2024, code);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = ex.body_leaves(0);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.invocations, 3, "diags: {:?}", ex.diags);
    assert_eq!(bs.failed, 0, "diags: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "syntax_errors: {:?}", ex.syntax_errors);
}

/// Regression for `cmov` & `ctutils`: nested `macro_rules!` passing `$tst:expr` / `$csel:expr` into brace-delimited
/// `asm! { ... };` with AArch64 `tst`, `cmp`, `cmn`, `csel`, `csinc`, `csinv`, `csneg`, `cset`, `cinc`, `cinv`, `cneg`,
/// and GP logical/arithmetic ops.
#[test]
fn inline_asm_cmov_tst_cmp_csel_and_bitwise() {
    let code = r#"
#[rustc_builtin_macro]
macro_rules! asm { () => {} }

macro_rules! csel {
    ($tst:expr, $csel:expr, $dst:expr, $src:expr, $condition:expr) => {
        unsafe {
            asm! {
                $tst,
                $csel,
                in(reg) $condition,
                inlateout(reg) *$dst,
                in(reg) *$src,
                in(reg) *$dst,
                options(pure, nomem, nostack),
            };
        }
    };
}

macro_rules! csel32 {
    ($csel:expr, $dst:expr, $src:expr, $condition:expr) => {
        csel!("tst {0:w}, 0xff", $csel, $dst, $src, $condition)
    };
}

fn cmovnz(dst: &mut u32, value: &u32, condition: u8) {
    csel32!("csel {1:w}, {2:w}, {3:w}, NE", dst, value, condition);
}

fn extra_ops(a: u64, b: u64) -> u64 {
    let mut out: u64;
    unsafe {
        asm!(
            "cmp {1}, {2}",
            "csel {0}, {1}, {2}, eq",
            "cset {0}, ne",
            "cinc {0:w}, {1:w}, eq",
            "and {0}, {1}, {2}",
            "ands {0:w}, {1:w}, #0xff",
            "mvn {0}, {1}",
            out(reg) out,
            in(reg) a,
            in(reg) b,
            options(pure, nomem, nostack),
        );
    }
    out
}
"#;
    let (mut ex, mut syn) = single_crate("cmov_asm_test", 2024, code);
    ex.start();
    ex.run(&mut syn, 16).unwrap();
    let leaves = fn_body_leaves(&ex);
    let bs = ex.expand_bodies(&mut syn, &leaves).unwrap();
    assert_eq!(bs.failed, 0, "diags: {:?}", ex.diags);
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    assert!(ex.syntax_errors.is_empty(), "syntax_errors: {:?}", ex.syntax_errors);
    assert_eq!(ex.inline_asms.len(), 2);
    // `extra_ops`'s direct `asm!` expands in body round 1; `cmovnz`'s `csel32!` -> `csel!` -> `asm!` expands in round 3.
    assert_eq!(
        ex.inline_asms[0].insns,
        vec![
            0xEB02_003F, // cmp x1, x2
            0x9A82_0020, // csel x0, x1, x2, eq
            0x9A9F_07E0, // cset x0, ne
            0x1A81_1420, // cinc w0, w1, eq
            0x8A02_0020, // and x0, x1, x2
            0x7200_1C20, // ands w0, w1, #0xff
            0xAA21_03E0, // mvn x0, x1
        ]
    );
    assert_eq!(ex.inline_asms[1].insns, vec![0x7200_1C1F, 0x1A83_1041]); // tst w0, #0xff; csel w1, w2, w3, ne
}
