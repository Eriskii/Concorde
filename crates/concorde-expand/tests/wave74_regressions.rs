//! Wave 74 regression tests:
//! - `pin-project-lite 0.2.19` `pinned_drop_cfg`: nested `#[cfg_attr(all(), cfg_attr(all(), cfg(any())))]` on
//!   macro-generated `impl Drop` inside `const _: () = { ... }` inside `#[test] fn` strips `compile_error!`,
//!   and `#[cfg_attr(all(), cfg(all()))]` keeps enabled impls (including `$m:meta` forwarding).
//! - `libc 0.2.192` `c_enum_vis`: empty `$field_vis:vis` forwarded through nested `macro_rules!` keeps
//!   generated `const` items private (`VIS_PRIV == 0`) while `pub` variants get `VIS_PUB == 1`.

use concorde_expand::arena::k;
use concorde_expand::cfg::CfgSet;
use concorde_expand::driver::{CrateInfo, ExpandInput, Expander};
use concorde_expand::syntax_glue::Syn;
use concorde_expand::tok::{Source, Symbols, Toks};
use concorde_lex::cpu::CpuLexer;

fn expand_with_core(code: &str, edition: u16, cfg: CfgSet, defer_bodies: bool) -> Expander {
    let core_stub = r#"
        #[macro_export]
        #[rustc_builtin_macro]
        macro_rules! compile_error { () => {}; }
        #[macro_export]
        #[rustc_builtin_macro]
        macro_rules! cfg { () => {}; }
    "#;
    let mut bytes = core_stub.as_bytes().to_vec();
    let user_start = bytes.len() as u32;
    bytes.extend_from_slice(code.as_bytes());
    let fs = [0u32, user_start, bytes.len() as u32];
    let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
    let mut toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    concorde_lex::mark_edition(&toks.kind, &mut toks.flags, &toks.aux, edition);
    let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());

    let mut syn = Syn::new(1).unwrap();
    let starts = vec![out.file_token_start[0], out.file_token_start[1]];
    let parsed = syn.parse(&toks, 0, toks.len(), &starts).unwrap();
    assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
    let arena = parsed.arena.into_arena();
    let roots: Vec<u32> = (0..arena.len())
        .filter(|&i| arena.kind(i) == k::FILE && arena.parent[i] == concorde_expand::arena::NONE)
        .map(|i| i as u32)
        .collect();
    assert_eq!(roots.len(), 2);

    let mut ex = Expander::new(ExpandInput {
        toks,
        src: Source::new(bytes),
        syms,
        arena,
        crates: vec![
            CrateInfo {
                name: "core".into(),
                edition,
                root: roots[0],
                cfg: cfg.clone(),
                env: vec![],
                deps: vec![],
            },
            CrateInfo {
                name: "testcrate".into(),
                edition,
                root: roots[1],
                cfg,
                env: vec![],
                deps: vec![("core".into(), 0)],
            },
        ],
    });
    ex.opts.defer_bodies = defer_bodies;
    ex.start();
    ex.run(&mut syn, 64).unwrap();
    for _ in 0..8 {
        let leaves: Vec<u32> = (0..ex.arena.len())
            .filter(|&i| {
                matches!(ex.arena.kind(i), k::FN_BODY | 91)
                    && !ex.body_root.contains_key(&(i as u32))
                    && !ex.is_dead(i)
            })
            .map(|i| i as u32)
            .collect();
        if leaves.is_empty() {
            break;
        }
        ex.expand_bodies(&mut syn, &leaves).unwrap();
    }
    ex
}

#[test]
fn pin_project_lite_nested_cfg_attr_strips_disabled_pinned_drop() {
    let base = r#"
        use core::compile_error;

        macro_rules! make_drop_impl {
            ($(#[$drop_attrs:meta])* impl PinnedDrop for $ty:ty { fn drop() { $($tt:tt)* } }) => {
                $(#[$drop_attrs])*
                impl Drop for $ty {
                    fn drop(&mut self) {
                        fn __drop_inner() {
                            $($tt)*
                        }
                        __drop_inner();
                    }
                }
            };
        }

        macro_rules! pin_project_like {
            (
                $(#[$attrs:meta])*
                struct $name:ident { $field:ident: $fty:ty }
                $(#[$drop_attrs:meta])*
                impl PinnedDrop for $self_ty:ty { fn drop() { $($tt:tt)* } }
            ) => {
                $(#[$attrs])*
                struct $name { $field: $fty }
                const _: () = {
                    make_drop_impl! {
                        $(#[$drop_attrs])*
                        impl PinnedDrop for $self_ty { fn drop() { $($tt)* } }
                    }
                };
            };
        }

        #[test]
        fn pinned_drop_cfg() {
            pin_project_like! {
                #[derive(Clone, Copy)]
                struct Disabled { field: u8 }

                #[cfg_attr(all(), cfg_attr(all(), cfg(any())))]
                impl PinnedDrop for Disabled {
                    fn drop() {
                        compile_error!("disabled PinnedDrop");
                    }
                }
            }

            pin_project_like! {
                struct Enabled { field: u8 }

                #[cfg_attr(all(), cfg(all()))]
                impl PinnedDrop for Enabled {
                    fn drop() {
                        let _ = 1u8;
                    }
                }
            }
        }
    "#;
    for defer in [false, true] {
        let ex = expand_with_core(base, 2021, CfgSet::from_lines(["test"]), defer);
        assert!(ex.syntax_errors.is_empty(), "defer={defer} syntax errors: {:?}", ex.syntax_errors);
        assert!(ex.diags.is_empty(), "defer={defer} unexpected diags: {:?}", ex.diags);
        let live_impls: Vec<String> = (0..ex.arena.len())
            .filter(|&i| ex.arena.kind(i) == k::IMPL && !ex.is_dead(i))
            .map(|i| {
                concorde_expand::print::tokens_to_string(
                    &ex.toks,
                    &ex.src,
                    &ex.syms,
                    ex.arena.tok_lo[i] as usize,
                    ex.arena.tok_hi[i] as usize,
                )
            })
            .collect();
        assert!(
            !live_impls.iter().any(|s| s.contains("Drop for Disabled")),
            "defer={defer}: disabled `impl Drop for Disabled` must be stripped, got {live_impls:?}"
        );
        assert!(
            live_impls.iter().any(|s| s.contains("Drop for Enabled")),
            "defer={defer}: enabled `impl Drop for Enabled` must remain live, got {live_impls:?}"
        );
    }

    // Positive control: flipping `cfg(any())` -> `cfg(all())` MUST fire `compile_error!`.
    let enabled = base.replace("cfg_attr(all(), cfg(any()))", "cfg_attr(all(), cfg(all()))");
    let ex_ctrl = expand_with_core(&enabled, 2021, CfgSet::from_lines(["test"]), false);
    assert!(
        ex_ctrl.diags.iter().any(|d| d.msg.contains("disabled PinnedDrop")),
        "positive control failed: expected compile_error!, got {:?}",
        ex_ctrl.diags
    );
}

#[test]
fn libc_c_enum_vis_keeps_default_variant_private() {
    let code = r#"
        macro_rules! c_enum {
            ($(
                $(#[repr($repr:ty)])?
                $vis:vis enum $ty_name:ident {
                    $(
                        $(#[$meta:meta])*
                        $field_vis:vis $variant:ident $(= $value:expr)?,
                    )+
                }
            )+) => {
                $(c_enum!(@single;
                    $(#[repr($repr)])?
                    $vis enum $ty_name {
                        $(
                            $(#[$meta])*
                            $field_vis $variant $(= $value)?,
                        )+
                    }
                );)+
            };
            (@single;
                $(#[repr($repr:ty)])?
                $vis:vis enum $ty_name:ident {
                    $(
                        $(#[$meta:meta])*
                        $field_vis:vis $variant:ident $(= $value:expr)?,
                    )+
                }
            ) => {
                $vis type $ty_name = $($repr)?;
                c_enum! {
                    @variant;
                    ty: $ty_name;
                    default: 0;
                    variants: [$(
                        $(#[$meta])*
                        $field_vis $variant $(= $value)?,
                    )+]
                }
            };
            (@variant; ty: $_ty:ty; default: $_idx:expr; variants: []) => {};
            (@variant; ty: $ty:ty; default: $def:expr; variants: [
                $(#[$meta:meta])*
                $field_vis:vis $variant:ident $(= $value:expr)?,
                $($tail:tt)*
            ]) => {
                $(#[$meta])*
                $field_vis const $variant: $ty = {
                    let r = $def;
                    $(let r = $value;)?
                    r
                };
                c_enum! { @variant; ty: $ty; default: $variant + 1; variants: [$($tail)*] }
            };
        }

        #[test]
        fn c_enum_vis() {
            mod priv1 {
                c_enum! {
                    #[repr(u8)]
                    pub enum e1 {
                        PRIV_ON_1 = 10,
                        pub PUB1 = PRIV_ON_1 * 2,
                    }
                }
            }
            mod priv2 {
                c_enum! {
                    #[repr(u16)]
                    pub enum e2 {
                        pub PRIV_ON_1 = 42,
                        pub PUB2 = PRIV_ON_1 * 2,
                    }
                }
            }
        }
    "#;
    let ex = expand_with_core(code, 2021, CfgSet::from_lines(["test"]), false);
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    let mut saw_e1_priv = false;
    let mut saw_e2_pub = false;
    for i in 0..ex.arena.len() {
        if ex.arena.kind(i) == k::CONST
            && !ex.is_dead(i)
            && ex.syms.text(&ex.src, ex.arena.payload[i]) == b"PRIV_ON_1"
        {
            let txt = concorde_expand::print::tokens_to_string(
                &ex.toks,
                &ex.src,
                &ex.syms,
                ex.arena.tok_lo[i] as usize,
                ex.arena.tok_hi[i] as usize,
            );
            let vis = ex.arena.flags(i) & concorde_syntax::ast::VIS_MASK;
            if txt.contains(": e1 =") {
                assert_eq!(vis, concorde_syntax::ast::VIS_PRIV, "priv1::PRIV_ON_1 must be private: {txt}");
                saw_e1_priv = true;
            } else if txt.contains(": e2 =") {
                assert_eq!(vis, concorde_syntax::ast::VIS_PUB, "priv2::PRIV_ON_1 must be pub: {txt}");
                saw_e2_pub = true;
            }
        }
    }
    assert!(saw_e1_priv && saw_e2_pub, "expected both PRIV_ON_1 consts (e1={saw_e1_priv}, e2={saw_e2_pub})");
}

#[test]
fn wave98_block_use_collapsing_and_qual_cache_isolation() {
    let code = r#"
        mod a {
            pub macro_rules! pick { () => { 10u32 }; }
            pub macro_rules! gpick { () => { 11u32 }; }
            pub(crate) use pick;
            pub(crate) use gpick;
            pub struct Dummy;
        }
        mod b {
            pub macro_rules! pick { () => { 20u32 }; }
            pub macro_rules! gpick { () => { 22u32 }; }
            pub(crate) use pick;
            pub(crate) use gpick;
        }
        use a::pick;
        use a::*;

        pub fn block_unrelated_use_uses_mod_scope() -> u32 {
            use a::Dummy;
            let _ = Dummy;
            pick!()
        }

        pub fn block_unrelated_use_uses_mod_glob() -> u32 {
            use a::Dummy;
            let _ = Dummy;
            gpick!()
        }

        pub fn block_shadow_bare_use_overrides_mod_scope() -> u32 {
            use b::pick;
            pick!()
        }

        pub fn block_shadow_glob_overrides_mod_scope() -> u32 {
            use b::*;
            gpick!()
        }

        pub fn block_qual_alias_is_isolated() -> u32 {
            use b as alias;
            alias::pick!()
        }

        pub fn sibling_block_qual_alias_picks_a() -> u32 {
            use a as alias;
            alias::pick!()
        }
    "#;
    let ex = expand_with_core(code, 2021, CfgSet::default(), false);
    assert!(ex.syntax_errors.is_empty(), "syntax errors: {:?}", ex.syntax_errors);
    assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
    let mut results: Vec<(String, String)> = Vec::new();
    for i in 0..ex.arena.len() {
        if ex.arena.kind(i) == k::FN && !ex.is_dead(i) {
            let name = String::from_utf8_lossy(ex.syms.text(&ex.src, ex.arena.payload[i])).into_owned();
            if !name.starts_with("block_") && !name.starts_with("sibling_") {
                continue;
            }
            let body = ex.arena.children(i).find(|&c| ex.arena.kind(c) == k::FN_BODY).unwrap();
            let root = *ex.body_root.get(&(body as u32)).expect("expanded body");
            let mut lits = String::new();
            for n in root as usize..ex.arena.end(root as usize) {
                if let Some(&eid) = ex.exp_of.get(&(n as u32)) {
                    let er = ex.expansions[eid as usize].root as usize;
                    lits.push_str(&concorde_expand::print::tokens_to_string(
                        &ex.toks,
                        &ex.src,
                        &ex.syms,
                        ex.arena.tok_lo[er] as usize,
                        ex.arena.tok_hi[er] as usize,
                    ));
                }
            }
            results.push((name, lits));
        }
    }
    let find = |n: &str| results.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str()).unwrap_or("");
    assert!(find("block_unrelated_use_uses_mod_scope").contains("10u32"), "{results:?}");
    assert!(find("block_unrelated_use_uses_mod_glob").contains("11u32"), "{results:?}");
    assert!(find("block_shadow_bare_use_overrides_mod_scope").contains("20u32"), "{results:?}");
    assert!(find("block_shadow_glob_overrides_mod_scope").contains("22u32"), "{results:?}");
    assert!(find("block_qual_alias_is_isolated").contains("20u32"), "{results:?}");
    assert!(find("sibling_block_qual_alias_picks_a").contains("10u32"), "{results:?}");
}
