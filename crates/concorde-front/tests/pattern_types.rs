//! Type macros in item headers: `type RawOsError = cfg_select! { .. };` lowers to the selected type, and a field
//! written as `pattern_type!(T is P)` to its base type with the valid range layout reads. GPU safety rule 0 for the
//! type stage's classification of `TY_MACRO` nodes: the kernel's op equals the twin's (`classify::ty_macro_op`) for
//! every such node of the std graph. Run with `--test-threads=1`.

mod common;

use concorde_syntax::ast;
use concorde_ty::classify::ty_macro_op;
use concorde_ty::consts::{NONE, dk, op, ty};
use concorde_ty::dump::Dump;
use concorde_ty::dump::pattern::{ValidRange, base_node, valid_range};

#[test]
fn header_type_macros() {
    let w = common::world();
    let a = &w.corpus.parsed.ast;
    let (head, size) = (a.head.as_slice(), a.size.as_slice());
    let (wpos, wrec) = (w.lowered.wpos.as_slice(), w.lowered.wrec.as_slice());
    let (mut paren, mut unsupported) = (0, 0);
    for n in 0..w.lowered.n_nodes {
        if ast::kind_of(head[n]) != ast::TY_MACRO || wpos[n] == NONE {
            continue;
        }
        let want = ty_macro_op(head, size, n);
        assert_eq!(wrec[wpos[n] as usize][3], want, "op of TY_MACRO node {n}");
        if want == op::PAREN { paren += 1 } else { unsupported += 1 }
    }
    eprintln!("TY_MACRO nodes: {paren} pattern types lowered as their base, {unsupported} unsupported");
    // The 20 fields of `core::num::niche_types` and `NonNull`'s; the 9 in the impl headers of `core::pat` and
    // `core::marker` stay unsupported.
    assert_eq!((paren, unsupported), (21, 9));

    let d = Dump::new(&w.corpus, &w.resolved, &w.lowered, Default::default());
    let printer = d.printer();
    let def = |path: &str, kind: u32| {
        d.defs.iter().find(|x| x.kind == kind && d.path(x.id) == path).unwrap_or_else(|| panic!("no def {path}")).id
    };
    // The alias written as `cfg_select!`.
    let alias = def("core::io::error::RawOsError", dk::TY_ALIAS);
    let ty_node = d.children(d.defs[alias as usize].node).into_iter().rfind(|&c| d.out_of(c).is_some()).unwrap();
    assert_eq!(d.out_of(ty_node), Some(ty::INT0 + 2), "RawOsError = i32");

    // Fields written as pattern types: the base type and the valid range.
    let field = |path: &str| {
        let s = def(path, dk::STRUCT);
        let f = d.defs.iter().find(|x| x.kind == dk::FIELD && x.parent == s).expect("field");
        let p = d.children(f.node).into_iter().find_map(|c| base_node(&d, c).map(|_| c)).expect("a pattern type");
        let base = d.out_of(p).expect("lowered");
        (printer.ty(base), valid_range(&d, p, base).expect("range"))
    };
    let r = |start: u128, end: u128| ValidRange { start, end: Some(end) };
    let cases = [
        ("core::num::niche_types::UsizeNoHighBit", "usize", r(0, i64::MAX as u128)),
        ("core::num::niche_types::Nanoseconds", "u32", r(0, 999_999_999)),
        ("core::num::niche_types::NonZeroU8Inner", "u8", r(1, 0xFF)),
        ("core::num::niche_types::NonZeroI32Inner", "i32", r(1, 0xFFFF_FFFF)),
        ("core::num::niche_types::I32NotAllOnes", "i32", r(0, 0xFFFF_FFFE)),
        ("core::num::niche_types::U64NotAllOnes", "u64", r(0, u64::MAX as u128 - 1)),
        ("core::num::niche_types::NonZeroCharInner", "char", r(1, 0x10_FFFF)),
        ("core::num::niche_types::NonZeroU128Inner", "u128", r(1, u128::MAX)),
        ("core::ptr::non_null::NonNull", "*const T", ValidRange { start: 1, end: None }),
    ];
    for (path, base, range) in cases {
        assert_eq!(field(path), (base.to_string(), range), "{path}");
    }
}
