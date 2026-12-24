// A raw pointer to a field of a local may step back to the fields before it, as intrusive lists do: optimized builds
// must not keep those in registers.
#![allow(unused_assignments)]

use std::hint::black_box as bb;
use std::mem::offset_of;

#[repr(C)]
struct Node {
    key: u64,
    seen: u32,
    tag: u8,
    link: u64,
}

#[inline(never)]
fn visit(link: *mut u64) -> u64 {
    let n = unsafe { &mut *link.cast::<u8>().sub(offset_of!(Node, link)).cast::<Node>() };
    n.seen += bb(1);
    n.tag ^= 3;
    bb(n.key) + n.link
}

#[inline(never)]
fn direct(k: u64) -> (u64, u32, u8) {
    let mut n = Node { key: k, seen: 0, tag: 8, link: 7 };
    let link = &raw mut n.link;
    let a = visit(link);
    n.key += 100;
    let b = visit(link);
    (a + b, n.seen, n.tag)
}

#[inline(never)]
fn through_the_whole(k: u64) -> (u64, u32, u8) {
    let mut n = Node { key: k, seen: 0, tag: 9, link: 7 };
    let link = unsafe { &raw mut (*(&raw mut n)).link };
    let a = visit(link);
    n.key += 100;
    (a + visit(link), n.seen, n.tag)
}

#[inline(never)]
fn in_a_tuple(k: u64) -> u64 {
    let mut t = (1u8, [k, 2 * k, 3 * k], 0u64);
    let last = &raw mut t.1[2];
    t.1[0] += 5;
    unsafe { *last = 40 };
    sum_back(last, 3) + t.1[2]
}

#[inline(never)]
fn sum_back(p: *const u64, n: usize) -> u64 {
    (0..n).map(|k| unsafe { *p.sub(k) }).sum()
}

// Large enough to live apart from the small locals.
#[repr(C)]
struct Large {
    head: [u64; 9],
    mark: u64,
}

#[inline(never)]
fn large(k: u64) -> u64 {
    let mut l = Large { head: [k; 9], mark: 1 };
    let mark = &raw const l.mark;
    l.head[8] = 50;
    let s = sum_back(mark, 4);
    l.head[8] = 60;
    s * 1000 + sum_back(mark, 2)
}

fn main() {
    println!("{:?} {:?}", direct(bb(5)), through_the_whole(bb(6)));
    println!("{} {}", in_a_tuple(bb(10)), large(bb(2)));
}
