//! T2: the impl index against a plain host recomputation from the arena, and against rustc's impl records.

mod common;

use concorde_resolve::consts::{NONE, dk};
use concorde_syntax::ast;
use concorde_ty::consts::tk;
use concorde_ty::harness::World;
use concorde_ty::index::{SIMP_BLANKET, iflag};
use concorde_ty::interner::TyView;

/// The simplified type of a type, computed on the host (a primitive reference for the shader's `simp_of`).
fn simp(v: &TyView, ty: u32) -> u32 {
    if ty == 0 || ty == u32::MAX || ty & (1 << 31) != 0 {
        return SIMP_BLANKET;
    }
    let e = v.ty(ty);
    let k = |x: u32| x << 24;
    match e.kind {
        tk::BOOL => k(1),
        tk::CHAR => k(2),
        tk::STR => k(3),
        tk::NEVER => k(4),
        tk::INT => k(5) | e.a,
        tk::UINT => k(6) | e.a,
        tk::FLOAT => k(7) | e.a,
        tk::TUPLE => k(8) | v.list(e.a).len() as u32,
        tk::ARRAY => k(9),
        tk::SLICE => k(10),
        tk::PTR_CONST => k(11),
        tk::PTR_MUT => k(11) | 1,
        tk::REF => k(12),
        tk::REF_MUT => k(12) | 1,
        tk::FN_PTR => k(13) | (v.list(e.a).len() as u32 - 2),
        tk::ADT => k(14) | (e.a & 0xFF_FFFF),
        tk::FOREIGN => k(15) | (e.a & 0xFF_FFFF),
        tk::DYN => k(16) | (v.list(e.a)[0] & 0xFF_FFFF),
        _ => SIMP_BLANKET,
    }
}

#[test]
fn index_matches_host_recomputation() {
    let w = World::std_all().unwrap();
    let l = w.lower().unwrap();
    assert_eq!(l.status.as_slice()[0], 0);
    let ix = &l.index;
    let (ni, nt, nh) =
        (ix.n_impls.as_slice()[0] as usize, ix.n_trait.as_slice()[0] as usize, ix.n_inherent.as_slice()[0] as usize);
    let (r0, r1) = (ix.irec0.as_slice(), ix.irec1.as_slice());
    // Impl records: one per alive IMPL node of the arena.
    let p = &w.corpus.parsed;
    let n_impl_nodes = (0..p.ast.n_nodes).filter(|&i| p.kind(i) == ast::IMPL).count();
    let dead = w.corpus.dead.as_slice();
    let alive = |mut i: usize| loop {
        if dead[i] != 0 {
            return false;
        }
        let par = p.ast.parent.as_slice()[i];
        if par == NONE {
            return true;
        }
        i = par as usize;
    };
    let n_alive = (0..p.ast.n_nodes).filter(|&i| p.kind(i) == ast::IMPL && alive(i)).count();
    assert!(n_impl_nodes >= n_alive);
    assert_eq!(ni, n_alive);
    assert_eq!(nt + nh, ni);
    let v = l.interner.view();
    for i in 0..ni {
        assert_eq!(r1[i][0], simp(&v, r0[i][2]), "simplified type of impl {i}");
        let is_trait = r0[i][3] & iflag::TRAIT != 0;
        assert_eq!(is_trait, r0[i][1] != NONE || p.flags(r1[i][2] as usize) & ast::F_TRAIT != 0);
    }
    // Trait impls are sorted by (trait, simp) and every record appears once.
    let (tk_, tv) = (&ix.tkeys.as_slice()[..nt], &ix.tvals.as_slice()[..nt]);
    assert!(tk_.windows(2).all(|x| x[0] <= x[1]), "trait keys sorted");
    let mut seen = vec![false; ni];
    for (j, &i) in tv.iter().enumerate() {
        assert!(!std::mem::replace(&mut seen[i as usize], true));
        let tr = if r0[i as usize][1] == NONE { w.r.limits.defs as u32 } else { r0[i as usize][1] };
        assert_eq!(tk_[j], (tr as u64) << 32 | r1[i as usize][0] as u64);
    }
    // Per-trait segments cover exactly the trait's impls; blanket impls are the tail.
    let mut total = 0;
    let n_defs = w.r.n(concorde_resolve::consts::slot::DEFS);
    for t in 0..n_defs {
        let (lo, hi, bl) = (ix.trait_lo.as_slice()[t], ix.trait_hi.as_slice()[t], ix.trait_bl.as_slice()[t]);
        if lo == NONE {
            continue;
        }
        assert!(lo < hi);
        total += (hi - lo) as usize;
        for j in lo..hi {
            assert_eq!((tk_[j as usize] >> 32) as usize, t);
            let blanket = tk_[j as usize] as u32 == SIMP_BLANKET;
            assert_eq!(blanket, bl != NONE && j >= bl, "blanket tail of trait {t}");
        }
    }
    assert_eq!(total, nt - tk_.iter().filter(|&&k| (k >> 32) as usize >= w.r.limits.defs).count());
    // Inherent impls sorted by simplified self type; the segments list each distinct key once.
    let hk = &ix.hkeys.as_slice()[..nh];
    assert!(hk.windows(2).all(|x| x[0] <= x[1]));
    let n_hseg = ix.n_hseg.as_slice()[0] as usize;
    assert_eq!(n_hseg, hk.iter().enumerate().filter(|&(j, &k)| j == 0 || hk[j - 1] != k).count());
    let n_tseg = ix.n_tseg.as_slice()[0] as usize;
    assert_eq!(n_tseg, tk_.iter().enumerate().filter(|&(j, &k)| j == 0 || tk_[j - 1] != k).count());
    println!("impls {ni}: {nt} trait ({n_tseg} keys), {nh} inherent ({n_hseg} keys)");
    let blanket = tk_.iter().filter(|&&k| k as u32 == SIMP_BLANKET).count();
    let incoherent = hk.iter().filter(|&&k| (k >> 24) != 14 && (k >> 24) != 15 && k != SIMP_BLANKET).count();
    let neg = (0..ni).filter(|&i| r0[i][3] & iflag::NEG != 0).count();
    let spec = (0..ni).filter(|&i| ix.spec_parent.as_slice()[i] != NONE).count();
    println!(
        "blanket {blanket}, incoherent inherent (primitives) {incoherent}, negative or reservation {neg}, with a specialization parent {spec}"
    );
    {
        let d = concorde_ty::dump::Dump::new(&w.corpus, &w.r, &l, Default::default());
        let sp: Vec<usize> = (0..n_defs).filter(|&t| ix.trait_special.as_slice()[t] != 0).collect();
        println!("traits with default items: {}", sp.len());
        for &t in sp.iter().take(12) {
            let cnt = (0..ni).filter(|&i| r0[i][1] as usize == t && ix.spec_parent.as_slice()[i] != NONE).count();
            println!("  {} : {} impls with parent", d.path(t as u32), cnt);
        }
        let mut shown = 0;
        for i in 0..ni {
            let sp = ix.spec_parent.as_slice()[i];
            if sp != NONE && shown < 6 {
                shown += 1;
                let p = d.printer();
                println!(
                    "  impl self {} <- {} trait {} tref {:?} / {:?}",
                    p.ty(r0[i][2]),
                    p.ty(r0[sp as usize][2]),
                    d.path(r0[i][1]),
                    v.list(r1[i][1]),
                    v.list(r1[sp as usize][1])
                );
            }
        }
    }
    assert!(blanket > 100, "blanket impls: {blanket}");
    assert!(incoherent > 20, "inherent impls on primitives: {incoherent}");
    // Specialization parents point to impls of the same trait.
    for i in 0..ni {
        let sp = ix.spec_parent.as_slice()[i];
        if sp != NONE {
            assert_eq!(r0[sp as usize][1], r0[i][1]);
            assert_ne!(sp as usize, i);
        }
    }
    let _ = dk::IMPL;
}

/// Regression for P0 #12 (`shaders/index.metal::header_ge` on `TK_FN_PTR`):
/// `TK_FN_PTR` list slot 0 stores a packed `(abi << 8) | safety` header word, NOT a `TyId`. Reading `ents[pool[pl]]`
/// on an ABI-bearing fn pointer (e.g. `extern "system-unwind" fn(u32)` -> header `20 << 8 = 5120`) previously read
/// out-of-bounds past `ents` on small crates and failed to reject ABI/safety mismatches during specialization.
#[test]
fn fn_ptr_header_ge_checks_abi_and_safety() {
    const SRC: &str = r#"
pub trait Tr {
    fn f();
}
impl<T> Tr for fn(T) {
    default fn f() {}
}
impl Tr for fn(u32) {
    fn f() {}
}
impl Tr for unsafe fn(u32) {
    fn f() {}
}
impl<T> Tr for extern "C" fn(T) {
    default fn f() {}
}
impl Tr for extern "C" fn(u32) {
    fn f() {}
}
impl Tr for extern "system-unwind" fn(u32) {
    fn f() {}
}
"#;
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("concorde-ty-index-fn-ptr");
    let w = World::new(vec![concorde_resolve::harness::write_crate(&dir, "fnptr_spec", &[("lib.rs", SRC)], 2021, &[])])
        .unwrap();
    let l = w.lower().unwrap();
    assert_eq!(l.status.as_slice()[0], 0, "lowering overflowed");

    let ix = &l.index;
    let ni = ix.n_impls.as_slice()[0] as usize;
    assert_eq!(ni, 6, "expected 6 fn-ptr impls");
    let r0 = ix.irec0.as_slice();
    let v = l.interner.view();

    // Identify each impl by its lowered self-type header word `(abi << 8) | safety` and whether its arg is generic.
    let find = |abi: u32, unsafe_flag: u32, concrete: bool| -> usize {
        (0..ni)
            .find(|&i| {
                let e = v.ty(r0[i][2]);
                if e.kind != tk::FN_PTR {
                    return false;
                }
                let list = v.list(e.a);
                let hdr = list[0];
                let arg_is_u32 = list.len() >= 3 && v.ty(list[1]).kind == tk::UINT;
                hdr == ((abi << 8) | unsafe_flag) && arg_is_u32 == concrete
            })
            .unwrap_or_else(|| panic!("missing fn-ptr impl abi={abi} unsafe={unsafe_flag} concrete={concrete}"))
    };

    let gen_rust = find(0, 0, false);
    let con_rust = find(0, 0, true);
    let con_unsafe = find(0, 1, true);
    let gen_c = find(1, 0, false);
    let con_c = find(1, 0, true);
    // `extern "system-unwind"` has ABI code >= 18 -> header word >= 4608, well past `ents.len()` on this tiny crate.
    let con_sys_unwind = (0..ni)
        .find(|&i| {
            let e = v.ty(r0[i][2]);
            e.kind == tk::FN_PTR && (v.list(e.a)[0] >> 8) > 10
        })
        .expect("missing extern \"system-unwind\" fn-ptr impl");
    let n_live_types = l.interner.ctl.as_slice()[0] as usize;
    assert!(
        v.list(v.ty(r0[con_sys_unwind][2]).a)[0] as usize > n_live_types,
        "test must exercise header word > live type count ({n_live_types}) to catch invalid ents[hdr] reads"
    );

    let sp = ix.spec_parent.as_slice();
    assert_eq!(sp[gen_rust], NONE, "generic fn(T) has no parent");
    assert_eq!(sp[con_rust], gen_rust as u32, "fn(u32) specializes fn(T)");
    assert_eq!(sp[con_unsafe], NONE, "unsafe fn(u32) must NOT specialize safe fn(T)");
    assert_eq!(sp[gen_c], NONE, "extern \"C\" fn(T) has no parent");
    assert_eq!(sp[con_c], gen_c as u32, "extern \"C\" fn(u32) specializes extern \"C\" fn(T)");
    assert_eq!(sp[con_sys_unwind], NONE, "extern \"system-unwind\" fn(u32) must NOT specialize fn(T) or extern \"C\" fn(T)");
}
