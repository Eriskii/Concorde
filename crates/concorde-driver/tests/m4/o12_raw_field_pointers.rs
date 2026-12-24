// A raw pointer to a field of a local may step back to the fields before it, as intrusive lists do: optimized builds
// must not keep those in registers.
#![allow(unused_assignments)]

use std::future::Future;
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

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pair {
    a: u32,
    b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Grid {
    first: u64,
    rows: [[Pair; 3]; 2],
    last: u64,
}

fn grid(k: u32) -> Grid {
    let row = |r: u32| [0, 1, 2].map(|c| Pair { a: k + 10 * r + c, b: k * (r + c) });
    Grid { first: 1000 + k as u64, rows: [row(0), row(1)], last: k as u64 }
}

/// The whole of the grid some part of which is `off` bytes from its start.
unsafe fn whole<T>(part: *mut T, off: usize) -> *mut Grid {
    unsafe { part.byte_sub(off).cast() }
}

const ROWS: usize = offset_of!(Grid, rows);

#[inline(never)]
fn behind_indices(k: u32, r: usize, c: usize) -> (Grid, u64) {
    let mut g = grid(k);
    let p = &raw mut g.rows[r][c].b;
    unsafe {
        let all = whole(p, ROWS + 24 * r + 8 * c + 4);
        (*all).first += 5;
        (*all).rows[1][0].a ^= 1;
        *p += (*all).last as u32;
        let sum = (*all).first + (*all).rows[0][2].b as u64;
        (g, sum)
    }
}

#[inline(never)]
fn behind_constants(k: u32) -> (u64, Pair) {
    let mut g = grid(k);
    let p = &raw mut g.rows[1][2];
    let row = std::ptr::addr_of_mut!(g.rows[1]);
    unsafe {
        (*whole(row, ROWS + 24)).last += 3;
        (*whole(p, ROWS + 40)).first *= 2;
        (g.first + g.last, *p.sub(4))
    }
}

#[inline(never)]
fn in_a_closure(k: u32) -> u64 {
    let g = grid(k);
    let f = move |c: usize| {
        let mut g = g;
        let p = &raw mut g.rows[0][c];
        unsafe {
            (*whole(p, ROWS + 8 * c)).first += c as u64;
            (*whole(p, ROWS + 8 * c)).first + (*p).a as u64
        }
    };
    f(1) + f(bb(2))
}

/// `&mut` that is a raw pointer at once: by a cast, by the type of a variable, of a parameter and of a field.
#[inline(never)]
fn by_a_cast(k: u64) -> (u64, u32, u8) {
    let mut n = Node { key: k, seen: 0, tag: 8, link: 7 };
    let link = &mut n.link as *mut u64;
    let a = visit(link);
    n.key += 100;
    (a + visit(link), n.seen, n.tag)
}

struct Entry {
    link: *mut u64,
}

#[inline(never)]
fn by_the_type(k: u64) -> (u64, u32, u8) {
    let mut n = Node { key: k, seen: 0, tag: 8, link: 7 };
    let link: *mut u64 = &mut n.link;
    let a = visit(link);
    n.key += 100;
    let b = visit(&mut n.link);
    n.key += 100;
    let e = Entry { link: &mut (n.link) };
    n.key += 100;
    (a + b + visit(e.link), n.seen, n.tag)
}

#[inline(never)]
fn read_back(k: u64) -> u64 {
    let mut l = Large { head: [k; 9], mark: 1 };
    let mark: *const u64 = &l.mark;
    l.head[8] = 50;
    let s = sum_back(mark, 4);
    l.head[8] = 60;
    s * 1000 + sum_back((&l.mark) as *const u64, 2) + sum_back(&l.head[bb(3)], 3)
}

/// Behind the frame offsets one instruction reaches.
#[inline(never)]
fn far_out(k: u32, i: usize) -> (u64, u64) {
    let mut big = [[k as u64; 1024]; 9];
    let mut g = grid(k);
    let p = &raw mut big[i][5];
    let q = &raw mut g.rows[i & 1][1].a;
    unsafe {
        *p.sub(1024 * i + 5) = 77;
        (*whole(q, ROWS + 24 * (i & 1) + 8)).last = 78;
    }
    bb(&mut big[1]);
    (big[0][0] + big[i][5], g.last + g.first)
}

async fn pause() -> usize {
    let mut waited = false;
    std::future::poll_fn(move |_| {
        if std::mem::replace(&mut waited, true) { std::task::Poll::Ready(1) } else { std::task::Poll::Pending }
    })
    .await
}

async fn in_a_future(k: u32) -> u64 {
    let mut g = grid(k);
    let p = &raw mut g.rows[pause().await][2];
    unsafe {
        (*whole(p, ROWS + 40)).first += 4;
        pause().await;
        (*whole(p, ROWS + 40)).last += (*p).a as u64;
    }
    g.first + g.last
}

fn wait<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

fn main() {
    println!("{:?} {:?}", direct(bb(5)), through_the_whole(bb(6)));
    println!("{} {}", in_a_tuple(bb(10)), large(bb(2)));
    println!("{:?} {:?} {}", by_a_cast(bb(5)), by_the_type(bb(6)), read_back(bb(2)));
    for k in [3, 8] {
        println!("{:?}", behind_indices(bb(k), bb(0), bb(1)));
        println!("{:?}", behind_indices(bb(k), bb(1), bb(2)));
        println!("{:?} {}", behind_constants(bb(k)), in_a_closure(bb(k)));
        println!("{:?} {}", far_out(bb(k), bb(8)), wait(in_a_future(bb(k))));
    }
}
