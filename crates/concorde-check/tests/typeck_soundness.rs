//! Wave 56 deep type-system soundness & completeness regression suite:
//! paired positive + negative tests across RPITIT / `async fn` in traits, GATs with lifetime/where bounds,
//! HRTB closures & `Fn`/`FnMut`/`FnOnce` kind enforcement, const-generic trait bounds & expressions,
//! DST / `CoerceUnsized` / trait-object upcasting (`dyn Sub -> dyn Super`), blanket-impl associated-type
//! projections, opaque `impl Trait` inference/opacity, and `?` operator `From`/`FromResidual` checking.

use concorde_check::ast::Body;
use concorde_check::cx::{Chk, Lang};
use concorde_check::exec::Verdict;
use concorde_check::prep;
use concorde_ty::solve_cpu::Solver;
use std::path::PathBuf;

#[test]
fn wave56_deep_type_system_soundness_and_completeness() {
    let src = r#"extern crate alloc;
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use core::pin::Pin;
use core::task::Poll;

// === 1. RPITIT & async fn in traits ===
pub trait Maker {
    fn items(&self) -> impl Iterator<Item = u32>;
}
pub struct GoodMaker;
impl Maker for GoodMaker {
    fn items(&self) -> impl Iterator<Item = u32> { [1, 2, 3].into_iter() }
}
pub fn ok_rpitit_concrete(m: &GoodMaker) -> Option<u32> { m.items().next() }
pub fn ok_rpitit_generic<M: Maker>(m: &M) -> Option<u32> { m.items().next() }

pub mod m_bad_maker_no_impl {
    use super::Maker;
    pub struct S;
    impl Maker for S {
        fn items(&self) -> impl Iterator<Item = u32> { 42u32 }
    }
}
pub mod m_bad_maker_wrong_item {
    use super::Maker;
    pub struct S;
    impl Maker for S {
        fn items(&self) -> impl Iterator<Item = u32> { [true, false].into_iter() }
    }
}
pub trait SendMaker {
    fn make(&self) -> impl Iterator<Item = Rc<u32>> + Send;
}
pub mod m_bad_send_maker {
    use super::{Rc, SendMaker};
    pub struct S;
    impl SendMaker for S {
        fn make(&self) -> impl Iterator<Item = Rc<u32>> + Send { [Rc::new(1u32)].into_iter() }
    }
}

pub trait AsyncSvc {
    async fn compute(&self, x: u32) -> u64;
}
pub struct GoodSvc;
impl AsyncSvc for GoodSvc {
    async fn compute(&self, x: u32) -> u64 { x as u64 + 1 }
}
pub async fn ok_async_trait_concrete(s: &GoodSvc) -> u64 { s.compute(41).await }
pub async fn ok_async_trait_generic<S: AsyncSvc>(s: &S) -> u64 { s.compute(41).await }
pub mod m_bad_svc {
    use super::AsyncSvc;
    pub struct S;
    impl AsyncSvc for S {
        async fn compute(&self, _x: u32) -> u64 { true }
    }
}

// === 2. GATs with lifetime & where bounds ===
pub trait Lending {
    type Item<'a> where Self: 'a;
    fn get<'a>(&'a self) -> Self::Item<'a>;
}
pub struct StrHolder(pub String);
impl Lending for StrHolder {
    type Item<'a> = &'a str where Self: 'a;
    fn get<'a>(&'a self) -> &'a str { &self.0 }
}
pub fn ok_gat_concrete(h: &StrHolder) -> usize { h.get().len() }
pub fn ok_gat_where_bound<L: Lending>(l: &L) -> usize where for<'a> L::Item<'a>: AsRef<str> {
    l.get().as_ref().len()
}
pub fn ok_gat_eq_bound<L: for<'a> Lending<Item<'a> = &'a str>>(l: &L) -> usize { l.get().len() }

pub mod m_bad_lending {
    use super::Lending;
    pub struct S;
    impl Lending for S {
        type Item<'a> = &'a str where Self: 'a;
        fn get<'a>(&'a self) -> Self::Item<'a> { 42u32 }
    }
}
pub fn bad_gat_missing_bound<L: Lending>(l: &L) {
    fn need_display<T: core::fmt::Display>(_: T) {}
    need_display(l.get());
}

pub trait Family {
    type Member<T>;
    fn wrap<T>(&self, x: T) -> Self::Member<T>;
}
pub struct BoxFam;
impl Family for BoxFam {
    type Member<T> = Box<T>;
    fn wrap<T>(&self, x: T) -> Box<T> { Box::new(x) }
}
pub fn ok_gat_family<F: Family>(f: &F, x: u32) -> F::Member<u32> { f.wrap(x) }
pub fn bad_gat_family_mismatch(f: &BoxFam) -> Box<bool> { f.wrap(42u32) }

pub trait Run<T> { fn run(value: T); }
pub trait Builder<X = ()> { type Item<T>: Run<T>; }
pub fn ok_gat_static<B: Builder>() { B::Item::<bool>::run(true) }
pub fn ok_gat_static_inferred<B: Builder>() { B::Item::run(true); B::Item::<_>::run(true) }
pub fn bad_gat_static_arity<B: Builder>() { B::Item::<bool, u8>::run(true) }
pub fn bad_gat_static_kind<B: Builder>() { B::Item::<4>::run(true) }
pub trait RestrictedMarker {}
pub trait Restricted { type Item<T: RestrictedMarker>: Run<T>; }
pub fn bad_gat_static_bound<B: Restricted>() { B::Item::<bool>::run(true) }
pub fn bad_gat_static_arg<B: Builder>() { B::Item::<bool>::run(1u8) }
pub fn bad_gat_static_unbound<F: Family>() { F::Member::<bool>::run(true) }

pub mod gat_literal {
    pub struct Record<T> { pub value: T }
    pub trait Builder {
        type Item<T>;
        fn good<T>(value: T) -> Self::Item<T>;
        fn bad<T>() -> Self::Item<T>;
    }
    pub struct Records;
    impl Builder for Records {
        type Item<T> = Record<T>;
        fn good<T>(value: T) -> Self::Item<T> { Self::Item { value } }
        fn bad<T>() -> Self::Item<T> { Self::Item { value: false } }
    }
}

// === 3. HRTB closures & Fn/FnMut/FnOnce kind enforcement ===
pub fn apply_hrtb<F: for<'a> Fn(&'a str) -> &'a str>(f: F, s: &str) -> usize { f(s).len() }
pub fn ok_hrtb_closure(s: &str) -> usize { apply_hrtb(|x| x.trim(), s) }
pub fn ok_hrtb_fn_ptr() -> for<'a> fn(&'a str) -> &'a str { |s| s.trim() }
pub fn bad_hrtb_ret(s: &str) -> usize { apply_hrtb(|x| x.len(), s) }
pub fn bad_hrtb_arity(s: &str) -> usize { apply_hrtb(|x, _y: u32| x, s) }
pub fn bad_hrtb_capturing_fn_ptr(k: usize) -> for<'a> fn(&'a str) -> &'a str { |s| &s[..k] }

pub fn need_fn<F: Fn() -> u32>(f: F) -> u32 { f() }
pub fn need_fn_mut<F: FnMut() -> u32>(mut f: F) -> u32 { f() }
pub fn ok_fn_to_fn_mut() -> u32 {
    let x = 5u32;
    need_fn_mut(|| x + 1)
}
pub fn ok_move_read_to_fn(s: String) -> u32 {
    need_fn(move || s.len() as u32)
}
pub fn ok_nested_move_copy_to_fn(x: u32) -> u32 {
    need_fn(|| {
        let g = move || x + 1;
        g()
    })
}
pub mod m_rustc_abi {
    pub enum Shape {
        Primitive,
        Array { count: usize },
        Arbitrary { in_memory_order: alloc::vec::Vec<usize> },
    }
    impl Shape {
        pub fn ok_rustc_abi_move_match_shorthand(&self) -> impl ExactSizeIterator<Item = usize> {
            let n = match self {
                Shape::Primitive => 1,
                Shape::Array { count } => *count,
                Shape::Arbitrary { in_memory_order } => in_memory_order.len(),
            };
            (0..n).map(move |i| match self {
                Shape::Primitive | Shape::Array { .. } => i,
                Shape::Arbitrary { in_memory_order } => in_memory_order[i],
            })
        }
    }
}
use m_rustc_abi::Shape;
pub struct Holder {
    pub items: alloc::vec::Vec<u32>,
}
pub fn ok_move_match_shorthand_fn(s: &Shape) -> u32 {
    need_fn(move || match s {
        Shape::Primitive | Shape::Array { .. } => 0,
        Shape::Arbitrary { in_memory_order } => in_memory_order.len() as u32,
    })
}
pub fn ok_ref_match_shorthand_non_copy_fn(h: &Holder) -> u32 {
    need_fn(|| {
        let Holder { items } = h;
        items.len() as u32
    })
}
pub fn ok_mut_ref_match_shorthand_fn_mut(h: &mut Holder) -> u32 {
    need_fn_mut(|| {
        let Holder { items } = h;
        items.push(1);
        items.len() as u32
    })
}
pub fn bad_fn_mut_to_fn() -> u32 {
    let mut x = 0u32;
    need_fn(|| { x += 1; x })
}
pub fn bad_let_fn_mut_to_fn() -> u32 {
    let mut x = 0u32;
    let c = || { x += 1; x };
    need_fn(c)
}
pub fn bad_fn_once_to_fn_mut(s: String) -> u32 {
    need_fn_mut(|| { drop(s); 1 })
}
pub fn bad_mut_ref_match_shorthand_to_fn(h: &mut Holder) -> u32 {
    need_fn(|| {
        let Holder { items } = h;
        items.push(1);
        items.len() as u32
    })
}
pub fn bad_move_shorthand_non_copy_to_fn_mut(h: Holder) -> u32 {
    need_fn_mut(|| {
        let Holder { items } = h;
        drop(items);
        1
    })
}

// === 4. Const-generic trait bounds & expressions ===
pub trait FixedLen<const N: usize> {
    fn len_const(&self) -> usize { N }
}
impl<T, const N: usize> FixedLen<N> for [T; N] {}
pub fn need_len4<T: FixedLen<4>>(_: &T) {}
pub struct Arr<const N: usize>(pub [u8; N]);
pub struct Flag<const B: bool>;
pub struct Neg<const K: i32>;
pub fn same_len<const N: usize>(_a: [u8; N], _b: [u8; N]) {}

pub fn ok_const_trait_infer(a: &[u8; 4]) -> usize { a.len_const() }
pub fn ok_const_expr_eq(a: Arr<{ 1 + 2 }>) -> Arr<3> { a }
pub fn bad_const_bound(a: &[u8; 3]) { need_len4(a); }
pub fn bad_const_expr(a: Arr<{ 1 + 2 }>) -> Arr<4> { a }
pub fn bad_same_const_param() { same_len([0u8; 3], [0u8; 4]); }
pub fn bad_bool_const(f: Flag<true>) -> Flag<false> { f }
pub fn bad_neg_const(n: Neg<-1>) -> Neg<1> { n }

// === 5. DST / CoerceUnsized / trait-object upcasting ===
pub trait TraitA { fn a(&self); }
pub trait TraitB { fn b(&self); }
pub trait Assoc2 { type A; type B; }
pub trait Grand { fn g(&self) -> u32; }
pub trait Super<T>: Grand { type Out; fn s(&self) -> Self::Out; }
pub trait Sub: Super<u32, Out = u64> {}
pub struct ImplSub;
impl Grand for ImplSub { fn g(&self) -> u32 { 1 } }
impl Super<u32> for ImplSub { type Out = u64; fn s(&self) -> u64 { 2 } }
impl Sub for ImplSub {}
pub struct MyDst<T: ?Sized>(pub u32, pub T);
pub struct PairDst<A, T: ?Sized>(pub A, pub T);
pub struct NotCoerce<T: ?Sized>(pub Box<T>);
pub struct NoImpl;

pub fn ok_upcast_ref(x: &dyn Sub) -> &dyn Super<u32, Out = u64> { x }
pub fn ok_upcast_transitive(x: &dyn Sub) -> &dyn Grand { x }
pub fn ok_upcast_box(x: Box<dyn Sub>) -> Box<dyn Grand> { x }
pub fn ok_upcast_pin_box(x: Pin<Box<dyn Sub>>) -> Pin<Box<dyn Grand>> { x }
pub fn ok_upcast_ptr(x: *const dyn Sub) -> *const dyn Grand { x }
pub fn ok_upcast_cast(x: &dyn Sub) -> &dyn Grand { x as &dyn Grand }
pub fn ok_upcast_drop_auto(x: &(dyn Sub + Send)) -> &dyn Grand { x }
pub fn ok_upcast_infer_holes(x: &dyn Sub) -> u64 {
    let y: &dyn Super<_, Out = _> = x;
    y.s()
}
pub fn ok_struct_unsize_slice(x: &MyDst<[u8; 3]>) -> &MyDst<[u8]> { x }
pub fn ok_struct_unsize_dyn(x: &MyDst<ImplSub>) -> &MyDst<dyn Grand> { x }

pub fn bad_upcast_unrelated_ref(x: &dyn TraitA) -> &dyn TraitB { x }
pub fn bad_upcast_unrelated_box(x: Box<dyn TraitA>) -> Box<dyn TraitB> { x }
pub fn bad_upcast_unrelated_ptr(x: *const dyn TraitA) -> *const dyn TraitB { x }
pub fn bad_upcast_unrelated_pin_box(x: Pin<Box<dyn TraitA>>) -> Pin<Box<dyn TraitB>> { x }
pub fn bad_upcast_unrelated_cast(x: &dyn TraitA) -> &dyn TraitB { x as &dyn TraitB }
pub fn bad_upcast_unrelated_box_cast(x: Box<dyn TraitA>) -> Box<dyn TraitB> { x as Box<dyn TraitB> }
pub fn bad_downcast_ref(x: &dyn Grand) -> &dyn Sub { x }
pub fn bad_downcast_cast(x: &dyn Grand) -> &dyn Sub { x as &dyn Sub }
pub fn bad_upcast_generic_mismatch(x: &dyn Sub) -> &dyn Super<bool, Out = u64> { x }
pub fn bad_upcast_generic_cast(x: &dyn Sub) -> &dyn Super<bool, Out = u64> { x as &dyn Super<bool, Out = u64> }
pub fn bad_upcast_assoc_mismatch(x: &dyn Sub) -> &dyn Super<u32, Out = bool> { x }
pub fn bad_same_principal_assoc_cast(x: &dyn Assoc2<A = u32, B = u32>) -> &dyn Assoc2<A = u32, B = bool> {
    x as &dyn Assoc2<A = u32, B = bool>
}
pub fn bad_cast_add_auto(x: &dyn TraitA) -> &(dyn TraitA + Send) { x as &(dyn TraitA + Send) }
pub fn bad_upcast_add_auto_cast(x: &dyn Sub) -> &(dyn Grand + Send) { x as &(dyn Grand + Send) }
pub fn bad_struct_unsize_no_impl(x: &MyDst<NoImpl>) -> &MyDst<dyn Grand> { x }
pub fn bad_struct_unsize_other_arg(x: &PairDst<u32, [u8; 3]>) -> &PairDst<bool, [u8]> { x }
pub fn bad_not_coerce_unsized(x: NotCoerce<u32>) -> NotCoerce<dyn core::fmt::Debug> { x }

// === 6. Associated-type projection under blanket impls ===
pub trait Marker { type Inner; fn inner(&self) -> Self::Inner; }
pub trait Blanket { type Out; fn out(&self) -> Self::Out; }
impl<T: Marker> Blanket for T {
    type Out = T::Inner;
    fn out(&self) -> Self::Out { self.inner() }
}
pub struct Wrap(pub u32);
impl Marker for Wrap { type Inner = u32; fn inner(&self) -> u32 { self.0 } }
pub fn ok_blanket_concrete(w: &Wrap) -> u32 { w.out() }
pub fn ok_blanket_generic<T: Marker<Inner = u32>>(t: &T) -> u32 { t.out() }
pub fn bad_blanket_ret(w: &Wrap) -> bool { w.out() }
pub fn bad_blanket_missing_marker(x: &NoImpl) { let _ = x.out(); }

// === 7. Opaque impl Trait inference & opacity ===
pub struct NoClone;
pub fn ok_opaque_iter_infer() -> impl Iterator<Item = u32> { [1, 2, 3].into_iter() }
pub fn ok_opaque_nested() -> impl Iterator<Item = impl Copy> { [1u32, 2].into_iter() }
pub fn ok_opaque_generic<T: Clone>(x: T) -> impl Clone { x }
pub fn make_opaque() -> impl Copy { 1u32 }
pub fn bad_opaque_no_impl() -> impl Clone { NoClone }
pub fn bad_opaque_assoc_mismatch() -> impl Iterator<Item = u32> { [true].into_iter() }
pub fn bad_opaque_conflict(c: bool) -> impl Copy { if c { 1u32 } else { 2u64 } }
pub fn bad_opaque_leak() -> u32 { make_opaque() }
pub fn bad_opaque_generic_missing_bound<T>(x: T) -> impl Clone { x }
pub fn bad_opaque_nested_no_impl() -> impl Iterator<Item = impl Clone> { [NoClone].into_iter() }
pub fn bad_opaque_not_send() -> impl Clone + Send { Rc::new(1u32) }
pub fn bad_opaque_fn_ret() -> impl Fn(u32) -> u32 { |_x| true }

// === 8. `?` operator From / FromResidual soundness ===
pub struct ErrA;
pub struct ErrB;
pub struct ErrC;
impl From<ErrA> for ErrC { fn from(_: ErrA) -> ErrC { ErrC } }

pub fn ok_try_same_err(x: Result<u32, ErrA>) -> Result<u32, ErrA> { Ok(x?) }
pub fn ok_try_from_err(x: Result<u32, ErrA>) -> Result<u32, ErrC> { Ok(x?) }
pub fn ok_try_opt(x: Option<u32>) -> Option<u32> { Some(x?) }
pub fn ok_try_poll_res(x: Result<u32, ErrA>) -> Poll<Result<u32, ErrC>> { Poll::Ready(Ok(x?)) }
pub fn bad_try_unrelated_err(x: Result<u32, ErrA>) -> Result<u32, ErrB> { Ok(x?) }
pub fn bad_try_opt_in_res(x: Option<u32>) -> Result<u32, ErrB> { Ok(x?) }
pub fn bad_try_res_in_opt(x: Result<u32, ErrA>) -> Option<u32> { Some(x?) }
pub fn bad_try_opt_in_unit(x: Option<u32>) { let _ = x?; }

// === 9. Inherent applicability before autoref and same-receiver trait fallback ===
pub trait Selected {}
impl Selected for u8 {}
pub struct Dispatch<T>(pub T);
impl<T: Selected> Dispatch<T> {
    pub fn choose(self) -> u8 { 0 }
    pub fn borrow_choice(&self) -> u8 { 0 }
    pub fn exclusive(self) {}
}
impl<T> Dispatch<T> {
    pub fn local(self) where T: Selected {}
}
pub trait Fallback { fn choose(self) -> bool; fn local(self); }
impl<T> Fallback for &Dispatch<T> {
    fn choose(self) -> bool { false }
    fn local(self) {}
}
pub fn ok_autoref_fallback() -> bool { Dispatch(false).choose() }
pub fn ok_literal_fallback() -> bool { Dispatch(1.0).choose() }
pub fn ok_generic_fallback<T>(v: Dispatch<T>) -> bool { v.choose() }
pub fn ok_bounded_inherent<T: Selected>(v: Dispatch<T>) -> u8 { v.choose() }
pub fn bad_inherent_result() -> bool { Dispatch(1u8).choose() }
pub fn bad_fallback_result() -> u8 { Dispatch(false).choose() }
pub fn bad_exclusive() { Dispatch(false).exclusive(); }
pub fn bad_method_local_bound() { Dispatch(false).local(); }
pub trait BorrowChoice { fn borrow_choice(&self) -> bool; }
impl<T> BorrowChoice for Dispatch<T> { fn borrow_choice(&self) -> bool { true } }
pub fn ok_known_fallback() -> bool { Dispatch(false).borrow_choice() }
pub fn bad_late_fallback() {
    let a = Dispatch(Default::default());
    let _: bool = a.borrow_choice();
    let _: bool = a.0;
}
pub struct Maybe<T: ?Sized>(pub T);
impl<T> Maybe<T> { pub fn which(&self) -> u8 { 0 } }
pub trait Which { fn which(&self) -> bool; }
impl<T: ?Sized> Which for Maybe<T> { fn which(&self) -> bool { false } }
pub fn ok_maybe_unsized<T: ?Sized>(x: &Maybe<T>) -> bool { x.which() }
pub fn ok_definitely_sized<T>(x: &Maybe<T>) -> u8 { x.which() }
impl<T: Marker<Inner = bool>> Dispatch<T> { pub fn projected(&self) -> bool { false } }
pub trait Projected { fn projected(&self) -> u8; }
impl<T> Projected for Dispatch<T> { fn projected(&self) -> u8 { 0 } }
pub fn ok_projection_fallback(v: Dispatch<Wrap>) -> u8 { v.projected() }
"#;

    let positives: &[&str] = &[
        "ok_rpitit_concrete",
        "ok_rpitit_generic",
        "ok_async_trait_concrete",
        "ok_async_trait_generic",
        "ok_gat_concrete",
        "ok_gat_where_bound",
        "ok_gat_eq_bound",
        "ok_gat_family",
        "ok_gat_static",
        "ok_gat_static_inferred",
        "gat_literal::{impl#0}::good",
        "ok_hrtb_closure",
        "ok_hrtb_fn_ptr",
        "ok_fn_to_fn_mut",
        "ok_move_read_to_fn",
        "ok_nested_move_copy_to_fn",
        "m_rustc_abi::{impl#0}::ok_rustc_abi_move_match_shorthand",
        "ok_move_match_shorthand_fn",
        "ok_ref_match_shorthand_non_copy_fn",
        "ok_mut_ref_match_shorthand_fn_mut",
        "ok_const_trait_infer",
        "ok_const_expr_eq",
        "ok_upcast_ref",
        "ok_upcast_transitive",
        "ok_upcast_box",
        "ok_upcast_pin_box",
        "ok_upcast_ptr",
        "ok_upcast_cast",
        "ok_upcast_drop_auto",
        "ok_upcast_infer_holes",
        "ok_struct_unsize_slice",
        "ok_struct_unsize_dyn",
        "ok_blanket_concrete",
        "ok_blanket_generic",
        "ok_opaque_iter_infer",
        "ok_opaque_nested",
        "ok_opaque_generic",
        "ok_try_same_err",
        "ok_try_from_err",
        "ok_try_opt",
        "ok_try_poll_res",
        "ok_autoref_fallback",
        "ok_literal_fallback",
        "ok_generic_fallback",
        "ok_bounded_inherent",
        "ok_maybe_unsized",
        "ok_definitely_sized",
        "ok_projection_fallback",
        "ok_known_fallback",
    ];

    let negatives: &[&str] = &[
        "m_bad_maker_no_impl::{impl#0}::items",
        "m_bad_maker_wrong_item::{impl#0}::items",
        "m_bad_send_maker::{impl#0}::make",
        "m_bad_svc::{impl#0}::compute",
        "m_bad_lending::{impl#0}::get",
        "bad_gat_missing_bound",
        "bad_gat_family_mismatch",
        "bad_gat_static_arg",
        "bad_gat_static_arity",
        "bad_gat_static_kind",
        "bad_gat_static_bound",
        "bad_gat_static_unbound",
        "gat_literal::{impl#0}::bad",
        "bad_hrtb_ret",
        "bad_hrtb_arity",
        "bad_hrtb_capturing_fn_ptr",
        "bad_fn_mut_to_fn",
        "bad_let_fn_mut_to_fn",
        "bad_fn_once_to_fn_mut",
        "bad_mut_ref_match_shorthand_to_fn",
        "bad_move_shorthand_non_copy_to_fn_mut",
        "bad_const_bound",
        "bad_const_expr",
        "bad_same_const_param",
        "bad_bool_const",
        "bad_neg_const",
        "bad_upcast_unrelated_ref",
        "bad_upcast_unrelated_box",
        "bad_upcast_unrelated_ptr",
        "bad_upcast_unrelated_pin_box",
        "bad_upcast_unrelated_cast",
        "bad_upcast_unrelated_box_cast",
        "bad_downcast_ref",
        "bad_downcast_cast",
        "bad_upcast_generic_mismatch",
        "bad_upcast_generic_cast",
        "bad_upcast_assoc_mismatch",
        "bad_same_principal_assoc_cast",
        "bad_cast_add_auto",
        "bad_upcast_add_auto_cast",
        "bad_struct_unsize_no_impl",
        "bad_struct_unsize_other_arg",
        "bad_not_coerce_unsized",
        "bad_blanket_ret",
        "bad_blanket_missing_marker",
        "bad_opaque_no_impl",
        "bad_opaque_assoc_mismatch",
        "bad_opaque_conflict",
        "bad_opaque_leak",
        "bad_opaque_generic_missing_bound",
        "bad_opaque_nested_no_impl",
        "bad_opaque_not_send",
        "bad_opaque_fn_ret",
        "bad_try_unrelated_err",
        "bad_try_opt_in_res",
        "bad_try_res_in_opt",
        "bad_try_opt_in_unit",
        "bad_inherent_result",
        "bad_fallback_result",
        "bad_exclusive",
        "bad_method_local_bound",
        "bad_late_fallback",
    ];

    // Prepare all bodies in the temp crate (`want` empty -> filter user crate bodies via crate prefix).
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let library = PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
    let path = std::env::temp_dir().join(format!("concorde_w56_soundness_{}.rs", std::process::id()));
    std::fs::write(&path, src).expect("write temp crate");
    let mut opts = concorde_front::Options::new(library);
    opts.lazy = true;
    opts.bodies = true;
    opts.lazy_std_bodies = true;
    opts.user = Some(concorde_load::UserCrate {
        name: "w56_soundness".into(),
        root: path.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let mut world = concorde_front::run(&opts, std::time::Instant::now())
        .expect("front")
        .into_world()
        .expect("world");
    let want: Vec<String> = positives
        .iter()
        .chain(negatives.iter())
        .map(|f| format!("w56_soundness::{f}"))
        .collect();
    let prep = prep::prepare(&mut world, &[], &[], &want).expect("prepare");
    let _ = std::fs::remove_file(&path);
    drop(world);

    let lang = Lang::new(&prep.facts);
    let body_refs: Vec<&Body> = prep.bodies.iter().collect();
    let mut chk = Chk::new(&prep.facts, &prep.sworld, Solver::new(&prep.sworld, prep.tcx), &lang, body_refs);
    chk.run();
    let (_, verdicts) = chk.typed_with_verdicts(false);
    let results: Vec<(String, Verdict)> = prep.body_paths.into_iter().zip(verdicts).collect();

    let find_verdict = |pat: &str| -> (&str, &Verdict) {
        let m: Vec<_> = results.iter().filter(|(p, _)| p.ends_with(pat)).collect();
        assert_eq!(m.len(), 1, "expected unique body ending with `{pat}`, got {m:?}");
        (m[0].0.as_str(), &m[0].1)
    };

    for &ok in positives {
        let suffix = format!("::{ok}");
        let (path, v) = find_verdict(&suffix);
        assert_eq!(v, &Verdict::Clean, "positive case `{path}` must be Clean, got {v:?}");
    }
    for &bad in negatives {
        let suffix = if bad.contains("::") { bad.to_string() } else { format!("::{bad}") };
        let (path, v) = find_verdict(&suffix);
        assert!(
            matches!(v, Verdict::TypeError(_)),
            "negative case `{path}` MUST report TypeError, got {v:?}"
        );
    }
}

/// Wave 74 regression suite covering the 3 `res2.json` type-inference & trait-bound fixes:
/// 1. `smallvec`: `From<&[A::Item]>`, `From<Vec<A::Item>>`, and `FromIterator<A::Item>` with `{integer}` literals.
/// 2. `anyhow`: `anyhow!({ 0 })` autoref specialization rejecting `TraitKind` (`{integer}: core::error::Error` -> `No`)
///    so `AdhocKind` wins.
/// 3. `bytemuck`: `from_bytes(bytes) as *const NonZeroU32 as *const u32` ref-to-ptr cast inference on pending `Call`.
#[test]
fn wave74_inference_smallvec_anyhow_bytemuck() {
    let src = r#"extern crate alloc;
use alloc::vec::Vec;
use core::fmt::{Debug, Display};
use core::num::NonZeroU32;

// === 1. SmallVec From<&[A::Item]> / From<Vec<A::Item>> / FromIterator<A::Item> ===
pub trait Array {
    type Item;
}
impl<T> Array for [T; 1] { type Item = T; }
impl<T> Array for [T; 2] { type Item = T; }
impl<T> Array for [T; 3] { type Item = T; }
impl<T> Array for [T; 16] { type Item = T; }

pub struct SmallVec<A: Array>(core::marker::PhantomData<A>);
impl<'a, A: Array> From<&'a [A::Item]> for SmallVec<A> where A::Item: Clone {
    fn from(_: &'a [A::Item]) -> Self { SmallVec(core::marker::PhantomData) }
}
impl<A: Array> From<Vec<A::Item>> for SmallVec<A> {
    fn from(_: Vec<A::Item>) -> Self { SmallVec(core::marker::PhantomData) }
}
impl<A: Array> From<A> for SmallVec<A> {
    fn from(_: A) -> Self { SmallVec(core::marker::PhantomData) }
}
impl<A: Array> core::iter::FromIterator<A::Item> for SmallVec<A> {
    fn from_iter<I: IntoIterator<Item = A::Item>>(_: I) -> Self { SmallVec(core::marker::PhantomData) }
}

pub fn ok_smallvec_from_slice() -> SmallVec<[u32; 2]> {
    SmallVec::<[u32; 2]>::from(&[1, 2, 3][..])
}
pub fn ok_smallvec_from_vec() -> SmallVec<[u8; 3]> {
    let v = alloc::vec![1, 2, 3, 4, 5];
    let sv: SmallVec<[u8; 3]> = SmallVec::from(v);
    sv
}
pub fn ok_smallvec_from_iter(len: usize) -> SmallVec<[usize; 16]> {
    let actual: SmallVec<[_; 16]> = (0..len).collect();
    actual
}
pub fn bad_smallvec_from_bool_slice() -> SmallVec<[bool; 2]> {
    SmallVec::<[bool; 2]>::from(&[1, 2][..])
}

// === 2. Anyhow autoref specialization on `{integer}` ===
pub struct MyError;
impl<E: core::error::Error + Send + Sync + 'static> From<E> for MyError {
    fn from(_: E) -> Self { MyError }
}
pub struct Adhoc;
pub trait AdhocKind: Sized {
    fn anyhow_kind(&self) -> Adhoc { Adhoc }
}
impl<T: ?Sized + Display + Debug + Send + Sync + 'static> AdhocKind for &T {}
impl Adhoc {
    pub fn new<M: Display + Debug + Send + Sync + 'static>(self, _: M) -> MyError { MyError }
}
pub struct Trait;
pub trait TraitKind: Sized {
    fn anyhow_kind(&self) -> Trait { Trait }
}
impl<E: Into<MyError>> TraitKind for E {}
impl Trait {
    pub fn new<E: Into<MyError>>(self, e: E) -> MyError { e.into() }
}

pub fn ok_anyhow_int_expr() -> MyError {
    let error = match { 0 } {
        error => (&error).anyhow_kind().new(error),
    };
    error
}

// === 3. Bytemuck `from_bytes(aligned_bytes) as *const NonZeroU32 as *const u32` ===
pub trait CheckedBitPattern {}
impl CheckedBitPattern for NonZeroU32 {}
pub fn from_bytes<T: CheckedBitPattern>(_s: &[u8]) -> &T { loop {} }

pub fn ok_bytemuck_ref_to_ptr_cast(aligned_bytes: &[u8], abcd: &u32) -> bool {
    core::ptr::eq(
        from_bytes(aligned_bytes) as *const NonZeroU32 as *const u32,
        abcd,
    )
}
pub fn bad_bytemuck_missing_bound(aligned_bytes: &[u8]) -> *const bool {
    from_bytes(aligned_bytes) as *const bool
}
"#;

    let positives = &[
        "ok_smallvec_from_slice",
        "ok_smallvec_from_vec",
        "ok_smallvec_from_iter",
        "ok_anyhow_int_expr",
        "ok_bytemuck_ref_to_ptr_cast",
    ];
    let negatives = &[
        "bad_smallvec_from_bool_slice",
        "bad_bytemuck_missing_bound",
    ];

    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let library = PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
    let path = std::env::temp_dir().join(format!("concorde_w74_inference_{}.rs", std::process::id()));
    std::fs::write(&path, src).expect("write temp crate");
    let mut opts = concorde_front::Options::new(library);
    opts.lazy = true;
    opts.bodies = true;
    opts.lazy_std_bodies = true;
    opts.user = Some(concorde_load::UserCrate {
        name: "w74_inference".into(),
        root: path.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let mut world = concorde_front::run(&opts, std::time::Instant::now())
        .expect("front")
        .into_world()
        .expect("world");
    let want: Vec<String> = positives
        .iter()
        .chain(negatives.iter())
        .map(|f| format!("w74_inference::{f}"))
        .collect();
    let prep = prep::prepare(&mut world, &[], &[], &want).expect("prepare");
    let _ = std::fs::remove_file(&path);
    drop(world);

    let lang = Lang::new(&prep.facts);
    let body_refs: Vec<&Body> = prep.bodies.iter().collect();
    let mut chk = Chk::new(&prep.facts, &prep.sworld, Solver::new(&prep.sworld, prep.tcx), &lang, body_refs);
    chk.run();
    let (_, verdicts) = chk.typed_with_verdicts(false);
    let results: Vec<(String, Verdict)> = prep.body_paths.into_iter().zip(verdicts).collect();

    let find_verdict = |pat: &str| -> (&str, &Verdict) {
        let m: Vec<_> = results.iter().filter(|(p, _)| p.ends_with(pat)).collect();
        assert_eq!(m.len(), 1, "expected unique body ending with `{pat}`, got {m:?}");
        (m[0].0.as_str(), &m[0].1)
    };

    for &ok in positives {
        let suffix = format!("::{ok}");
        let (path, v) = find_verdict(&suffix);
        assert_eq!(v, &Verdict::Clean, "positive case `{path}` must be Clean, got {v:?}");
    }
    for &bad in negatives {
        let suffix = format!("::{bad}");
        let (path, v) = find_verdict(&suffix);
        assert!(
            matches!(v, Verdict::TypeError(_)),
            "negative case `{path}` MUST report TypeError, got {v:?}"
        );
    }
}
