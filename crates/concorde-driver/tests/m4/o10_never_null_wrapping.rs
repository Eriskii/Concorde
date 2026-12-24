// What is never null, and what only looks like it: `wrapping_add` gets to null from a pointer that is not, `NonZero` to 0
// from a number that is not, and a reference that exists in one arm of a branch says nothing about the other arm.
use std::hint::black_box;
use std::num::NonZeroU64;
use std::ptr::NonNull;

#[inline(always)]
fn low(r: &u64) -> usize { (r as *const u64 as usize) & 7 }
#[inline(always)]
fn twice(r: &u64) -> usize { (r as *const u64 as usize).wrapping_mul(2) | 1 }

// The marked copy sits in one arm; the arm is cheap enough to become a select.
#[inline(never)]
fn arm(o: Option<&u64>) -> usize { match o { Some(r) => low(r), None => 9 } }
#[inline(never)]
fn arm2(o: Option<&u64>) -> usize { let a = match o { Some(r) => twice(r) & 1, None => 4 }; a + o.is_none() as usize * 10 }
#[inline(never)]
fn arm_loop(v: &[Option<&u64>]) -> usize {
    let mut n = 0;
    for o in v { n += match *o { Some(r) => twice(r) & 1, None => 100 }; if o.is_none() { n += 1000 } }
    n
}
struct Link<'a> { next: Option<&'a Link<'a>>, k: u64 }
#[inline(never)]
fn kind(l: &Link) -> u64 { let a = if let Some(n) = l.next { n.k } else { 77 }; if l.next.is_none() { a + 1 } else { a } }
#[inline(never)]
fn boxed(b: &Option<Box<u64>>) -> usize { let x = match b { Some(b) => low(b), None => 5 }; if b.is_none() { x + 20 } else { x } }

// Never 0, but one more is.
#[inline(never)]
fn next_id(x: NonZeroU64) -> Option<NonZeroU64> { NonZeroU64::new(x.get().wrapping_add(1)) }
#[inline(never)]
fn next_id_at(x: &NonZeroU64) -> bool { x.get().wrapping_add(1) == 0 }
#[inline(never)]
fn step_id(x: &NonZeroU64, by: u64) -> bool { x.get().wrapping_add(by * 8) == 0 }
#[inline(never)]
fn around(p: NonNull<u8>) -> bool { p.as_ptr().wrapping_add(1).is_null() }
#[inline(never)]
fn around_by(p: NonNull<u64>, n: usize) -> bool { p.as_ptr().wrapping_add(n).is_null() }
#[inline(never)]
fn around_loop(p: NonNull<u8>) -> u32 { let mut q = p.as_ptr(); let mut n = 0; while !q.is_null() && n < 50 { q = q.wrapping_add(1); n += 1 } n }
#[inline(never)]
fn id_loop(x: NonZeroU64) -> u32 { let mut q = x.get(); let mut n = 0; while q != 0 && n < 50 { q = q.wrapping_add(1); n += 1 } n }
// Null plus nothing is null.
#[inline(never)]
fn end(p: *const u32, n: usize) -> bool { unsafe { p.add(n) }.is_null() }

fn main() {
    let x = 5u64;
    println!("{} {}", arm(black_box(None)), arm(black_box(Some(&x))));
    println!("{} {}", arm2(black_box(None)), arm2(black_box(Some(&x))));
    println!("{}", arm_loop(black_box(&[None, Some(&x), None])));
    let a = Link { next: None, k: 3 }; let b = Link { next: Some(&a), k: 4 };
    println!("{} {}", kind(black_box(&a)), kind(black_box(&b)));
    println!("{} {}", boxed(black_box(&None)), boxed(black_box(&Some(Box::new(1)))));
    let m = NonZeroU64::MAX;
    println!("{:?} {}", next_id(black_box(m)), next_id_at(black_box(&m)));
    println!("{}", step_id(black_box(&NonZeroU64::new(u64::MAX - 15).unwrap()), black_box(2)));
    let top = NonNull::new(usize::MAX as *mut u8).unwrap();
    println!("{} {}", around(black_box(top)), around_loop(black_box(NonNull::new((usize::MAX - 9) as *mut u8).unwrap())));
    println!("{}", around_by(black_box(NonNull::new((usize::MAX - 15) as *mut u64).unwrap()), black_box(2)));
    println!("{}", id_loop(black_box(NonZeroU64::new(u64::MAX - 9).unwrap())));
    println!("{} {}", end(black_box(std::ptr::null()), black_box(0)), end(black_box(&7u32), black_box(1)));
}
