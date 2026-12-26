//! Defaults of generic parameters that mention other parameters (`struct UnitHeader<R, Offset = <R as
//! Reader>::Offset>`): a use that leaves the argument out gets a copy of the default reading its arguments
//! (`shaders/inst.metal`), for structs and for aliases, chained defaults included. On a tiny crate, so it is also the
//! first GPU run of a changed instance kernel; the kernels' tables equal the twin's (`concorde_ty::inst`). Run with
//! `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-ty --test defaults -- --test-threads=1`.

use concorde_resolve::harness::write_crate;
use concorde_ty::dump::Dump;
use concorde_ty::harness::World;

const SRC: &str = r#"
pub trait Rd { type Off; }
pub struct E;
impl Rd for E { type Off = u32; }
pub struct H<R: Rd, O = <R as Rd>::Off> { r: R, o: O }
pub struct P<T>(T);
pub struct C<T, U = P<T>, V = P<U>>(T, U, V);
pub type A<R, O = <R as Rd>::Off> = (R, O);
pub fn f(h: H<E>) {}
pub fn g<R: Rd>(h: H<R>) {}
pub fn k(a: A<E>) {}
pub fn c(x: C<u8>) {}
pub fn d(x: C<u8, u16>) {}
pub fn e(x: H<E, i8>) {}
pub trait Lp<R: Rd, O = <R as Rd>::Off> {}
pub fn t<R: Rd, L: Lp<R>>(l: L) {}
pub fn u<R: Rd, L>(l: L) where L: Lp<R> {}
pub trait Fr<Q = <Self as Rd>::Off> {}
pub struct Fc<const N: usize, T = [u8; N]>(T);
pub fn fc4(x: Fc<4>) {}
pub fn fcm<const M: usize>(x: Fc<M>) {}
pub fn fcx(x: Fc<3, u16>) {}
pub trait Sup: Rd + Fr {}
impl Fr for E {}
pub struct Table<const L: usize> {}
pub type DefaultImpl = Table<1>;
pub struct Crc<W, I = DefaultImpl>(W, I);
pub fn crc_default(x: Crc<u32>) {}
pub struct Opt {}
pub struct Operator<const C1: char, const C2: char = '\0', const C3: char = '\0', const C4: char = '\0'> {}
pub type Comma = Operator<','>;
pub struct DelimitedVec<T, D, P = Opt, const MIN: usize = 0, const MAX: usize = { usize::MAX }>(T, D, P);
pub type CommaDelimitedVec<T, P = Opt, const MIN: usize = 0, const MAX: usize = { usize::MAX }> = DelimitedVec<T, Comma, P, MIN, MAX>;
pub struct RangedU8<const MIN: u8, const MAX: u8> {}
pub struct RangedI8<const MIN: i8, const MAX: i8> {}
pub struct RangedU128<const MIN: u128, const MAX: u128> {}
pub struct RangedI128<const MIN: i128, const MAX: i128> {}
pub fn unsynn_default(x: CommaDelimitedVec<u32>) {}
pub fn deranged_u8(x: RangedU8<1, { u8::MAX }>) {}
pub fn deranged_i8(x: RangedI8<{ i8::MIN }, { i8::MAX }>) {}
pub fn deranged_u128(x: RangedU128<1, { u128::MAX }>) {}
pub fn deranged_i128(x: RangedI128<{ i128::MIN }, { i128::MAX }>) {}
pub const SLOTS: usize = 4096;
pub type ArrAlias<T, const N: usize> = [T; N];
pub struct Wrap<T, const N: usize>([T; N]);
pub type WrapAlias<T, const N: usize> = Wrap<T, N>;
pub fn alias_const_item(x: ArrAlias<usize, SLOTS>, y: WrapAlias<u8, SLOTS>) {}
"#;

#[test]
fn defaults_read_the_use_sites_arguments() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("concorde-ty-defaults");
    let w = World::new(vec![write_crate(&dir, "defaults", &[("lib.rs", SRC)], 2021, &[])]).unwrap();
    let l = w.lower().unwrap();
    let a = &w.corpus.parsed.ast;
    let (head, size) = (&a.head.as_slice()[..a.n_nodes], &a.size.as_slice()[..a.n_nodes]);
    let parent = &a.parent.as_slice()[..a.n_nodes];
    let (steps, t) =
        concorde_ty::inst::compare(&l, head, size, parent, w.r.pres.as_slice(), w.r.d0.as_slice()).unwrap();
    let dflt = t.winst[..t.cw as usize].iter().filter(|x| x[1] != u32::MAX).count();
    eprintln!("{} W nodes, {dflt} use sites with default instances, INST_SCAN max {}", t.cw, steps.at("INST_SCAN"));
    let d = Dump::new(&w.corpus, &w.r, &l, Default::default());
    let sig = |name: &str| {
        let key = format!("defaults::{name}");
        let r = d.records().into_iter().find(|r| r.tag == "fn" && r.key == key).expect(name);
        r.line()
    };
    let want = [
        ("f", "fn(defaults::H<defaults::E, <defaults::E as defaults::Rd>::Off>)"),
        ("g", "fn(defaults::H<R, <R as defaults::Rd>::Off>)"),
        ("k", "fn((defaults::E, <defaults::E as defaults::Rd>::Off))"),
        ("c", "fn(defaults::C<u8, defaults::P<u8>, defaults::P<defaults::P<u8>>>)"),
        ("d", "fn(defaults::C<u8, u16, defaults::P<u16>>)"),
        ("e", "fn(defaults::H<defaults::E, i8>)"),
        // A const parameter in a default reads the use site's argument (`T = [u8; N]`).
        ("fc4", "fn(defaults::Fc<4, [u8; 4]>)"),
        ("fcm", "fn(defaults::Fc<M, [u8; M]>)"),
        ("fcx", "fn(defaults::Fc<3, u16>)"),
        ("crc_default", "fn(defaults::Crc<u32, defaults::Table<1>>)"),
        (
            "unsynn_default",
            "fn(defaults::DelimitedVec<u32, defaults::Operator<44, 0, 0, 0>, defaults::Opt, 0, 18446744073709551615>)",
        ),
        ("deranged_u8", "fn(defaults::RangedU8<1, 255>)"),
        ("deranged_i8", "fn(defaults::RangedI8<18446744073709551488, 127>)"),
        ("deranged_u128", "fn(defaults::RangedU128<1, 340282366920938463463374607431768211455>)"),
        (
            "deranged_i128",
            "fn(defaults::RangedI128<170141183460469231731687303715884105728, 170141183460469231731687303715884105727>)",
        ),
        ("alias_const_item", "fn([usize; {const ..}], defaults::Wrap<u8, {const ..}>)"),
    ];
    for (name, ty) in want {
        let line = sig(name);
        assert!(line.contains(ty), "{name}: {line}\n  want {ty}");
    }
    // Trait clauses (`Dump::pred_records` needs the `Sized` lang item, which this `no_core` crate lacks): the trait
    // refs `[Self, args..]` of the clauses with a trait, by owner.
    let p = d.printer();
    let mut clauses = vec![];
    for i in 0..l.crows.as_slice()[0] as usize {
        let r0 = l.prow0.as_slice()[i];
        if r0[1] & 0xFF != 1 || r0[3] == u32::MAX {
            continue;
        }
        let owner = d.def_of(r0[0]).map(|o| d.path(o)).unwrap_or_default();
        clauses.push(format!("{owner}: {}", p.args(r0[2])));
    }
    let impl_ref = d.records().into_iter().map(|r| r.line()).find(|l| l.contains("trait=defaults::Fr"));
    let impl_ref = impl_ref.expect("impl Fr for E");
    for want in [
        "defaults::t: L, R, <R as defaults::Rd>::Off",
        "defaults::u: L, R, <R as defaults::Rd>::Off",
        "defaults::Sup: Self, <Self as defaults::Rd>::Off",
    ] {
        assert!(clauses.iter().any(|c| c == want), "no clause {want}:\n{}", clauses.join("\n"));
    }
    assert!(impl_ref.contains("trait=defaults::Fr<<defaults::E as defaults::Rd>::Off>"), "{impl_ref}");
}
