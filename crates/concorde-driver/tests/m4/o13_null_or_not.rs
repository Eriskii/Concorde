use std::hint::black_box as bb;
use std::mem::{ManuallyDrop, MaybeUninit, transmute_copy};
use std::num::NonZeroU64;
use std::ptr::{NonNull, null, null_mut};
use std::rc::Rc;

// The same function for types that may and may not be null.
#[inline(never)] fn zero<T>(x: T) -> bool { let x = ManuallyDrop::new(x); unsafe { transmute_copy::<T, u64>(&x) == 0 } }
#[inline(never)] fn zero_at<T>(x: &T) -> bool { unsafe { transmute_copy::<T, u64>(x) == 0 } }
#[inline(never)] fn pass<T>(x: T) -> T { bb(()); x }
#[inline(never)] fn first<T: Copy>(v: &[T]) -> bool { let x = v[0]; zero(x) }
#[inline(never)] fn ra(x: &u8) -> bool { (x as *const u8).is_null() }
#[inline(never)] fn rb(x: *const u8) -> bool { x.is_null() }
#[inline(never)] fn rc(x: Option<&u8>) -> bool { x.is_none() }
#[inline(never)] fn rd(x: usize) -> bool { x == 0 }
#[repr(C)] #[derive(Clone, Copy)] union U { r: &'static u8, n: u64 }
#[repr(transparent)] #[derive(Clone, Copy)] struct W(*const u8);
#[repr(transparent)] #[derive(Clone, Copy)] struct V(NonNull<u8>);

// Null may get this far: the reference is only made behind the test, or behind nothing at all.
#[inline] fn deref(x: &u64) -> u64 { *x + (x as *const u64).is_null() as u64 * 1000 }
#[inline(never)] fn after(p: *const u64) -> (bool, u64) { let n = p.is_null(); let v = if n { 7 } else { unsafe { deref(&*p) } }; (n, v) }
#[inline(never)] fn both(p: *const u64, c: bool) -> u64 { let mut s = 0; if c { s += unsafe { deref(&*p) } } if p.is_null() { s += 100 } if !c { s += p.is_null() as u64 } s }
#[inline(never)] fn exits(p: *const u64, k: u64) -> Result<u64, u64> { let n = p.is_null() as u64; if k == 0 { return Err(n) } Ok(unsafe { deref(&*p) } + n * 9) }
#[inline(never)] fn in_loop(p: *const u64, n: u64) -> u64 { let mut s = 0; for i in 0..n { if i & 1 == 1 { s += unsafe { deref(&*p) } } if p.is_null() { s += 50 } } s }

// A word that is a reference for one tag and 0 for another.
#[repr(C)] struct Tagged { tag: u64, w: u64 }
#[inline(never)] fn by_tag(t: &Tagged) -> u64 { let r = if t.tag == 1 { let r: &u64 = unsafe { *(&t.w as *const u64 as *const &u64) }; r as *const u64 as u64 } else { t.w }; (r == 0) as u64 }
#[inline(never)] fn tags(ts: &[Tagged], pick: &Tagged) -> u64 { let mut s = 0; for t in ts { if pick.tag == 1 { let r: &u64 = unsafe { *(&pick.w as *const u64 as *const &u64) }; s += *r } s = s * 3 + (pick.w == 0) as u64 + by_tag(t) } s }

// Steps: inside of an object, by nothing from null, and around the end of memory.
#[inline(never)] fn add(p: *const u32, n: usize) -> bool { unsafe { p.add(n) }.is_null() }
#[inline(never)] fn sub(p: *const u32, n: usize) -> bool { unsafe { p.sub(n) }.is_null() }
#[inline(never)] fn wadd(p: *const u32, n: usize) -> bool { p.wrapping_add(n).is_null() }
#[inline(never)] fn wsub(p: *const u32, n: usize) -> bool { p.wrapping_sub(n).is_null() }
#[inline(never)] fn wbyte(p: *const [u8; 24], n: isize) -> bool { p.wrapping_byte_offset(n).is_null() }
#[inline(never)] fn wodd(p: *const [u8; 24], n: usize) -> bool { p.wrapping_add(n).is_null() }
#[inline(never)] fn wback(r: &u32, n: usize) -> bool { (r as *const u32).wrapping_sub(n).wrapping_add(1).is_null() }
#[inline(never)] fn walk(mut p: *const u8, by: usize) -> u64 { let mut n = 0; while !p.is_null() { p = p.wrapping_add(by); n += 1 } n }
#[inline(never)] fn down(r: &u64) -> u64 { let mut p = r as *const u64 as *const u8; let mut n = 0; loop { p = p.wrapping_sub(p as usize / 2 + 1); n += 1; if p.is_null() { return n } } }
#[inline(never)] fn masks(r: &u64, m: usize) -> bool { let p = ((r as *const u64 as usize) & m) as *const u64; p.is_null() }
#[inline(never)] fn diff(a: &u64, b: &u64) -> bool { (a as *const u64 as usize - b as *const u64 as usize) as *const u8 == null() }
#[repr(C)] struct F { a: u64, b: u64 }
#[inline(never)] fn field0(p: *const F) -> bool { unsafe { &raw const (*p).a }.is_null() }
#[inline(never)] fn outer(b: *const u64) -> bool { b.wrapping_byte_sub(std::mem::offset_of!(F, b)).cast::<F>().is_null() }

// Lists that end at null.
struct Node { v: u64, next: *const Node }
#[inline(never)] fn raw_list(mut p: *const Node) -> u64 { let mut s = 0; while let Some(n) = unsafe { p.as_ref() } { s = s * 3 + n.v; p = n.next } s + p.is_null() as u64 }
struct Bn { v: u64, next: Option<Box<Bn>> }
#[inline(never)] fn box_list(mut p: &Option<Box<Bn>>) -> u64 { let mut s = 0; while let Some(n) = p { s = s * 3 + n.v; p = &n.next } s }
#[inline(never)] fn reverse(mut p: Option<Box<Bn>>) -> Option<Box<Bn>> { let mut out = None; while let Some(mut n) = p { p = n.next.take(); n.next = out; out = Some(n) } out }
// A pointer that sometimes steps and sometimes is loaded.
#[inline(never)] fn mixed(v: &[*const u64], a: &[u64]) -> u64 { let mut p = a.as_ptr(); let mut s = 0; for (i, &q) in v.iter().enumerate() { if p.is_null() { s += 1000; p = a.as_ptr() } else { s += unsafe { *p } } p = if i % 3 == 0 { q } else { unsafe { p.add(1) } } } s + p.is_null() as u64 }

#[derive(Clone, Copy)] enum E<'a> { A(&'a u64, u64), B(u64), C }
#[inline(never)] fn e(x: E) -> u64 { match x { E::A(r, n) => *r + n, E::B(n) => n * 2, E::C => 5 } }
#[inline(never)] fn pair(x: Option<(&u64, &u64)>, y: (Option<&u64>, &u64)) -> u64 { x.map_or(3, |(a, b)| a + b) * 10 + y.0.map_or(4, |a| *a) + y.1 }
#[inline(never)] fn strs(x: Option<&str>, y: Option<&[u8]>) -> usize { x.map_or(50, |s| s.len()) + y.map_or(7, |s| s.len()) }
#[inline(never)] fn nz(x: Option<NonZeroU64>, y: NonZeroU64) -> u64 { x.map_or(9, |v| v.get()) + (y.get() == 0) as u64 }
#[inline(never)] fn call(f: Option<extern "C" fn(u64) -> u64>) -> u64 { f.map_or(11, |f| f(4)) }
extern "C" fn twice(x: u64) -> u64 { x * 2 }
extern "C" fn c_ref(x: Option<&u64>) -> u64 { x.map_or(13, |x| *x) }
#[inline(never)] fn units(n: usize) -> usize { let v = vec![(); n]; let mut c = 0; for _ in v.iter() { c += 1 } let mut it = v.iter(); it.next_back(); c * 100 + it.count() }
#[inline(never)] fn find<'a>(v: &'a [[u8; 24]], k: u8) -> Option<&'a [u8; 24]> { v.iter().rev().find(|x| x[3] == k) }
trait T { fn go(&self) -> u64; }
impl T for () { fn go(&self) -> u64 { (self as *const ()).is_null() as u64 + 1 } }
impl T for u64 { fn go(&self) -> u64 { *self } }
#[inline(never)] fn objs(v: &[Option<Rc<dyn T>>]) -> u64 { v.iter().map(|x| x.as_ref().map_or(17, |x| x.go())).fold(0, |s, x| s * 7 + x) }

fn main() {
    let (a, b) = (5u64, 6u64); let byte = 1u8; let p8 = bb(&byte as *const u8);
    let n8 = bb(null::<u8>());
    println!("types {:?}", [zero(&byte), zero(p8), zero(n8), zero(0usize), zero(bb(0u64)), zero(None::<&u8>), zero(Some(&byte)), zero(NonNull::<u8>::dangling()), zero(NonZeroU64::new(1).unwrap()), zero(None::<NonZeroU64>), zero(None::<Box<u8>>), zero(W(n8)), zero(V(NonNull::dangling())), zero(U { n: bb(0) }), zero(MaybeUninit::<&u8>::zeroed()), zero(None::<fn()>), zero(main as fn()), zero(null_mut::<Node>()), zero([bb(0u64)]), zero((n8,)), zero(None::<Rc<u8>>)]);
    println!("places {:?}", [zero_at(&&byte), zero_at(&n8), zero_at(&None::<&u8>), zero_at(&U { n: 0 }), zero_at(&MaybeUninit::<Box<u8>>::zeroed()), zero_at(&W(n8)), zero_at(&V(NonNull::dangling())), zero_at(&None::<NonNull<u8>>), first(&[n8]), first(&[&byte]), first(&[None::<&u8>]), first(&[W(n8)]), first(&[0u64]), first(&[U { n: 0 }])]);
    println!("same {:?}", [ra(&byte), rb(p8), rb(n8), rc(Some(&byte)), rc(None), rd(bb(0)), rd(1), pass(n8).is_null(), pass(None::<&u8>).is_none(), pass(None::<Box<u8>>).is_none(), pass(&byte) as *const u8 == null(), pass(1u64) == 0 ]);
    println!("after {:?} {:?} {} {} {} {:?} {:?} {:?} {} {} {}", after(&a), after(null()), both(&a, true), both(&a, false), both(null(), false), exits(null(), 0), exits(&a, 0), exits(&a, 1), in_loop(&a, 6), in_loop(null(), 1), in_loop(&a, 1));
    let ts: Vec<Tagged> = (0..6).map(|i| Tagged { tag: i % 3, w: if i % 3 == 1 { &a as *const u64 as u64 } else { i / 3 } }).collect();
    println!("tags {:?} {:?}", ts.iter().map(by_tag).collect::<Vec<_>>(), ts.iter().map(|t| tags(&ts, t)).collect::<Vec<_>>());
    let w = [1u32, 2, 3, 4]; let end = usize::MAX / 4 + 1; let at = |x: usize| bb(x as *const u32);
    println!("steps {:?}", [add(&w[0], 4), add(null(), 0), sub(&w[3], 3), sub(null(), 0), wadd(at(16), end - 4), wadd(null(), 0), wadd(null(), 1), wadd(at(16), 1), wsub(at(16), 4), wsub(at(16), 3), wbyte(at(24).cast(), -24), wbyte(at(24).cast(), 24), wodd(at(48).cast(), usize::MAX - 1), wodd(at(48).cast(), 1), wback(&w[0], &w[0] as *const u32 as usize / 4 + 1), wback(&w[0], 1)]);
    println!("walk {} {} {} {} {} {} {} {} {} {}", walk((-64isize) as *const u8, 8), walk(null(), 1), down(&a) > 5, masks(&a, 0), masks(&a, usize::MAX), diff(&a, &a), field0(null()), field0(&F { a: 1, b: 2 }), outer(at(8).cast()), outer(&a));
    let l3 = Node { v: 3, next: null() }; let l2 = Node { v: 2, next: &l3 }; let l1 = Node { v: 1, next: &l2 };
    let bl = (1..6).fold(None, |n, v| Some(Box::new(Bn { v, next: n })));
    println!("lists {} {} {} {} {}", raw_list(&l1), raw_list(null()), box_list(&bl), box_list(&None), box_list(&reverse(bl)));
    let arr: Vec<u64> = (1..20).collect(); let ps: Vec<*const u64> = (0..12).map(|i| if i % 2 == 0 { null() } else { &arr[i] }).collect();
    println!("mixed {} {}", mixed(&ps, &arr), mixed(&ps[..1], &arr));
    println!("enums {} {} {} {} {} {} {} {} {}", e(E::A(&a, 0)), e(E::B(0)), e(E::C), pair(None, (None, &a)), pair(Some((&a, &b)), (Some(&b), &a)), strs(None, None), strs(Some(""), Some(&[])), nz(None, NonZeroU64::MIN), nz(NonZeroU64::new(3), NonZeroU64::MAX));
    println!("calls {} {} {} {} {} {}", call(None), call(Some(twice)), c_ref(bb(None)), c_ref(Some(&b)), units(bb(0)), units(bb(3)));
    let v: Vec<[u8; 24]> = (0..9).map(|i| [i % 4; 24]).collect();
    println!("find {:?} {:?} {:?}", find(&v, 2).map(|x| x.as_ptr() as usize - v.as_ptr() as usize), find(&v, 9), find(&[], 0));
    println!("objs {}", objs(&[None, Some(Rc::new(())), Some(Rc::new(8u64)), None]));
}
