//! The pre-seeded symbols the stages look names up by: every one the resolver and the type stages ask for exists, with
//! the id the lexer gives it (so the well-known tables are constants, no text lookup).

use concorde_lex::sym::{self, PRESEEDED};
use concorde_resolve::consts::{PRIM_NAMES, wk};
use concorde_ty::TyWellKnown;
use concorde_ty::consts::attr;

fn id(name: &str) -> Option<u32> {
    PRESEEDED.iter().position(|p| *p == name).map(|i| i as u32)
}

#[test]
fn every_name_the_stages_use_is_seeded() {
    for n in attr::NAMES.iter().chain(&["Output"]).chain(&PRIM_NAMES) {
        assert!(id(n).is_some(), "{n} is not pre-seeded");
    }
    for n in [
        "std",
        "core",
        "prelude",
        "rust_2015",
        "rust_2018",
        "rust_2021",
        "rust_2024",
        "macro_export",
        "macro_use",
        "prelude_import",
        "non_exhaustive",
        "no_implicit_prelude",
        "rustc_builtin_macro",
        "$crate",
        "cfg",
        "cfg_attr",
        "derive",
        "path",
        "repr",
        "test",
        "inline",
        "no_mangle",
        "doc",
        "allow",
    ] {
        assert!(id(n).is_some(), "{n} is not pre-seeded");
    }
    let t = TyWellKnown::from_lookup(id);
    assert!(t.attrs.iter().all(|&a| a != concorde_ty::consts::NONE));
    let w = concorde_resolve::WellKnown::from_lookup(id);
    for i in [
        wk::MACRO_EXPORT,
        wk::MACRO_USE,
        wk::PRELUDE_IMPORT,
        wk::NON_EXHAUSTIVE,
        wk::NO_IMPLICIT_PRELUDE,
        wk::BUILTIN_MACRO,
        wk::DOLLAR_CRATE,
        wk::UNDERSCORE,
    ]
    .into_iter()
    .chain(wk::PRIM0..wk::PRIM0 + PRIM_NAMES.len())
    {
        assert_ne!(w.syms[i], u32::MAX, "well-known slot {i}");
    }
    assert!(
        w.std != u32::MAX
            && w.core != u32::MAX
            && w.prelude != u32::MAX
            && w.rust_edition.iter().all(|&e| e != u32::MAX)
    );
    // The constants of `sym` are what the table says.
    assert_eq!(PRESEEDED[sym::S_CFG_ATTR as usize], "cfg_attr");
    assert_eq!(w.syms[wk::PRIM0], sym::S_I8);
    // The one name that is not text: `$crate` is `aux == DOLLAR_CRATE`, the resolver is told so.
    assert_eq!(concorde_front::inputs::well_known().syms[wk::DOLLAR_CRATE], concorde_expand::tok::DOLLAR_CRATE);
}
