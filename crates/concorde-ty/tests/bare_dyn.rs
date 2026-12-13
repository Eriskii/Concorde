//! Bare trait objects in headers (editions 2015 and 2018: `&Tr`, `Box<Fn(u8) -> u8>` without `dyn`): a type path that
//! names a trait lowers to the object type `dyn Tr` makes (`shaders/kids.metal` `bare_trait_kids`, `lower.metal`). On a
//! tiny crate, so it is also the first GPU run of the changed kernels. Run with
//! `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-ty --test bare_dyn -- --test-threads=1`.

use concorde_resolve::harness::write_crate;
use concorde_ty::dump::Dump;
use concorde_ty::harness::World;

const SRC: &str = r#"
pub trait Tr { fn name(&self) -> u8; }
pub trait Gen<T, U = u16> { type Out; }
pub trait Fnish<A> { type Output; }
pub unsafe auto trait Au {}
pub struct H { b: *const Tr, d: *const dyn Tr }
pub fn f(x: &Tr, y: &dyn Tr) {}
pub fn g(x: *const Gen<u8, Out = i8>, y: *const dyn Gen<u8, Out = i8>) {}
pub fn h(x: *const Gen<u8, u32, Out = ()>) {}
pub fn k(x: *const Au) {}
pub fn m(x: *const Fnish(u8) -> u16, y: *const dyn Fnish(u8) -> u16, z: *const Fnish(), v: *const dyn Fnish()) {}
"#;

#[test]
fn bare_trait_paths_are_objects() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("concorde-ty-bare-dyn");
    let w = World::new(vec![write_crate(&dir, "bare", &[("lib.rs", SRC)], 2015, &[])]).unwrap();
    let l = w.lower().unwrap();
    let d = Dump::new(&w.corpus, &w.r, &l, Default::default());
    let recs: Vec<String> = d.records().into_iter().map(|r| r.line()).collect();
    for r in &recs {
        eprintln!("{r}");
    }
    let find = |key: &str| recs.iter().find(|l| l.contains(key)).cloned().unwrap_or_default();
    // The bare form and the `dyn` form are one type.
    let f = find("bare::f");
    assert!(f.contains("fn(&dyn bare::Tr, &dyn bare::Tr)"), "{f}");
    let g = find("bare::g");
    assert!(g.contains("fn(*const dyn bare::Gen<u8, u16, Out = i8>, *const dyn bare::Gen<u8, u16, Out = i8>)"), "{g}");
    let h = find("bare::h");
    assert!(h.contains("fn(*const dyn bare::Gen<u8, u32, Out = ()>)"), "{h}");
    let k = find("bare::k");
    assert!(k.contains("fn(*const dyn bare::Au)"), "{k}");
    let m = find("bare::m");
    let (a, b) = ("*const dyn bare::Fnish<(u8,), Output = u16>", "*const dyn bare::Fnish<(), Output = ()>");
    assert!(m.contains(&format!("fn({a}, {a}, {b}, {b})")), "{m}");
    assert!(!recs.iter().any(|l| l.contains("{error}") || l.contains("unsupported")), "an error type is left");
}
