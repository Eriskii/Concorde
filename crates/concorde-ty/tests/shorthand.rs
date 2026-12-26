//! Trait refs of 20 arguments in associated type paths (`<T as Big<P0, .., P19>>::Name`, `T::Name` through a bound
//! and through a supertrait, `Self::Name` in the trait, a generic associated type) and in projection bounds (`T:
//! Big<.., Name = u8>`): the kernels read every argument (`shaders/lower.metal`, `shaders/preds.metal`; they had arrays
//! of 16 and lost the rest without a word), a `Self::Name` row has room for the trait's identity list (`ty_kids_count`
//! pads it), and every shorthand type equals the CPU twin's (`concorde_ty::shorthand`, GPU safety rule 0). On a tiny
//! crate, so it is also the first GPU run of the changed kernels:
//! `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-ty --test shorthand -- --test-threads=1`; the std graph
//! with `--ignored`.

use concorde_resolve::harness::write_crate;
use concorde_ty::dump::Dump;
use concorde_ty::harness::World;

const SRC: &str = r#"
pub trait Big<A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19> { type Name; type G<X>; }
pub trait Sub<A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19>: Big<A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19> {}
pub trait Own<A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19> { type Name; fn own(&self) -> Self::Name; fn gen<X>(&self) -> Self::Name; }
pub trait Nine<A0, A1, A2, A3, A4, A5, A6, A7, A8> { type Name; fn get(&self) -> Self::Name; }
pub struct W<T>(T);
pub fn m1<T: Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>(x: <T as Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>>::Name) {}
pub fn m3<T: Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>(x: T::Name) {}
pub fn m3h<T: Sub<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>(x: T::Name) {}
pub fn gat<T: Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>(x: T::G<u8>) {}
pub fn proj<T: Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19, Name = u8>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>() {}
pub fn projh<T: Sub<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19, Name = u16>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>() {}
pub type Al<T, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19> = W<<T as Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>>::Name>;
pub fn al<T: Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>(x: Al<T, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>) {}
pub trait TryInto<T> { type Error; }
pub trait TryConv { fn try_conv<T>(self) -> Self::Error where Self: TryInto<T>; }
pub struct Boxed<X>(X);
impl<X> Boxed<X> { pub fn err<T>(self) -> Self::Error where Self: TryInto<T> { loop {} } }
pub trait Float { type Unsigned; const SIGN_MASK: <Self>::Unsigned; fn mask(&self) -> <Self>::Unsigned; fn raw(&self) -> <(Self)>::Unsigned; }
impl Float for f32 { type Unsigned = u32; const SIGN_MASK: <Self>::Unsigned = 0; const SIGN_MASK_PAREN: <(Self)>::Unsigned = 0; fn mask(&self) -> <Self>::Unsigned { 0 } fn raw(&self) -> <(Self)>::Unsigned { 0 } }
pub fn uq_param<T: Float>(x: <(T)>::Unsigned) -> <T>::Unsigned { x }
// Petgraph-style 4-hop diamond supertrait hierarchy (`IntoEdgesDirected -> IntoEdges -> IntoEdgeReferences -> Data -> GraphBase::NodeId`).
pub trait GraphBase { type NodeId; type EdgeId; }
pub trait Data: GraphBase { type NodeWeight; }
pub trait GraphRef: GraphBase {}
pub trait IntoEdgeReferences: Data { type EdgeRef; }
pub trait IntoNeighbors: GraphRef { type Neighbors; }
pub trait IntoEdges: IntoEdgeReferences + IntoNeighbors { type Edges; }
pub trait IntoNeighborsDirected: IntoNeighbors { type NeighborsDirected; }
pub trait IntoEdgesDirected: IntoEdges + IntoNeighborsDirected { type EdgesDirected; fn edges_directed(self, a: Self::NodeId) -> Self::EdgesDirected; }
pub struct Reversed<G>(G);
impl<G: IntoEdgesDirected> GraphBase for Reversed<G> { type NodeId = G::NodeId; type EdgeId = G::EdgeId; }
impl<G: IntoEdgesDirected> Data for Reversed<G> { type NodeWeight = G::NodeWeight; }
impl<G: IntoEdgesDirected> GraphRef for Reversed<G> {}
impl<G: IntoEdgesDirected> IntoEdgeReferences for Reversed<G> { type EdgeRef = G::EdgeRef; }
impl<G: IntoEdgesDirected> IntoNeighbors for Reversed<G> { type Neighbors = G::Neighbors; }
impl<G: IntoEdgesDirected> IntoEdges for Reversed<G> { type Edges = G::Edges; }
impl<G: IntoEdgesDirected> IntoNeighborsDirected for Reversed<G> { type NeighborsDirected = G::NeighborsDirected; }
impl<G: IntoEdgesDirected> IntoEdgesDirected for Reversed<G> { type EdgesDirected = G::EdgesDirected; fn edges_directed(self, a: Self::NodeId) -> Self::Edges { loop {} } }
pub fn deep_diamond<G: IntoEdgesDirected>(n: G::NodeId) -> G::EdgeId { loop {} }
"#;

/// Every shorthand W node's alias type against the twin's, and the static kid counts with their row room.
fn gpu_equals_twin(w: &World, l: &concorde_ty::Lowered) -> usize {
    let a = &w.corpus.parsed.ast;
    let s = concorde_ty::shorthand::Src {
        parent: &a.parent.as_slice()[..a.n_nodes],
        ppos: l.ppos.as_slice(),
        pres: w.r.pres.as_slice(),
        d0: w.r.d0.as_slice(),
    };
    let (n, st) = concorde_ty::shorthand::compare(l, &s).unwrap_or_else(|e| panic!("{e}"));
    eprintln!(
        "{n} shorthand types equal the twin's; PROJ_ARGS max {}, PROJ_BACK max {}",
        st.at("PROJ_ARGS"),
        st.at("PROJ_BACK")
    );
    n
}

#[test]
fn twenty_arguments() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("concorde-ty-shorthand");
    let w = World::new(vec![write_crate(&dir, "sh", &[("lib.rs", SRC)], 2021, &[])]).unwrap();
    let l = w.lower().unwrap();
    let d = Dump::new(&w.corpus, &w.r, &l, Default::default());
    let recs: Vec<String> = d.records().into_iter().map(|r| r.line()).collect();
    let find = |key: &str| recs.iter().find(|l| l.contains(key)).cloned().unwrap_or_default();
    let refp = "P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19";
    let refa = "A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19";
    for (name, want) in [
        ("sh::m1", format!("fn(<T as sh::Big<{refp}>>::Name)")),
        ("sh::m3", format!("fn(<T as sh::Big<{refp}>>::Name)")),
        ("sh::m3h", format!("fn(<T as sh::Big<{refp}>>::Name)")),
        ("sh::gat", format!("fn(<T as sh::Big<{refp}>>::G<u8>)")),
        ("sh::al", format!("fn(sh::W<<T as sh::Big<{refp}>>::Name>)")),
        ("sh::Own::own", format!("-> <Self as sh::Own<{refa}>>::Name")),
        ("sh::Own::gen", format!("-> <Self as sh::Own<{refa}>>::Name")),
        ("sh::Nine::get", "-> <Self as sh::Nine<A0, A1, A2, A3, A4, A5, A6, A7, A8>>::Name".to_string()),
        ("sh::TryConv::try_conv", "-> <Self as sh::TryInto<T>>::Error".to_string()),
        ("sh::{impl#0}::err", "-> <sh::Boxed<X> as sh::TryInto<T>>::Error".to_string()),
        ("sh::Float::mask", "-> <Self as sh::Float>::Unsigned".to_string()),
        ("sh::Float::raw", "-> <Self as sh::Float>::Unsigned".to_string()),
        ("sh::{impl#1}::SIGN_MASK", "<f32 as sh::Float>::Unsigned".to_string()),
        ("sh::{impl#1}::SIGN_MASK_PAREN", "<f32 as sh::Float>::Unsigned".to_string()),
        ("sh::{impl#1}::mask", "-> <f32 as sh::Float>::Unsigned".to_string()),
        ("sh::{impl#1}::raw", "-> <f32 as sh::Float>::Unsigned".to_string()),
        ("sh::uq_param", "fn(<T as sh::Float>::Unsigned) -> <T as sh::Float>::Unsigned".to_string()),
        ("sh::IntoEdgesDirected::edges_directed", "fn(Self, <Self as sh::GraphBase>::NodeId) -> <Self as sh::IntoEdgesDirected>::EdgesDirected".to_string()),
        ("sh::{impl#9}::edges_directed", "fn(sh::Reversed<G>, <sh::Reversed<G> as sh::GraphBase>::NodeId) -> <sh::Reversed<G> as sh::IntoEdges>::Edges".to_string()),
        ("sh::deep_diamond", "fn(<G as sh::GraphBase>::NodeId) -> <G as sh::GraphBase>::EdgeId".to_string()),
    ] {
        let line = find(&format!("\t{name}\t"));
        assert!(line.contains(&want), "{name}: {line}\n  want {want}");
    }
    // The projection clauses of `proj` and `projh`: the whole trait ref of `Big` (the second through the `Sub` hop).
    let p = d.printer();
    let mut clauses = vec![];
    for i in 0..l.crows.as_slice()[0] as usize {
        let r0 = l.prow0.as_slice()[i];
        if r0[1] & 0xFF != concorde_ty::consts::pk::PROJ || r0[2] == u32::MAX || r0[2] == 0 {
            continue;
        }
        let owner = d.def_of(r0[0]).map(|o| d.path(o)).unwrap_or_default();
        clauses.push(format!("{owner}: {} == {}", p.ty(r0[2]), p.ty(r0[3])));
    }
    for want in [
        format!("sh::proj: <T as sh::Big<{refp}>>::Name == u8"),
        format!("sh::projh: <T as sh::Big<{refp}>>::Name == u16"),
    ] {
        assert!(clauses.iter().any(|c| c == &want), "no clause {want}:\n{}", clauses.join("\n"));
    }
    assert!(gpu_equals_twin(&w, &l) >= 7);
}

#[test]
#[ignore]
fn std_graph() {
    let w = World::std_all().unwrap();
    let l = w.lower().unwrap();
    assert!(gpu_equals_twin(&w, &l) > 1000);
}
