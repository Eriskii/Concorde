// A raw pointer to a field of a small local steps back to the fields before it, in every mode: the default one drops
// stores to parts of the frame it thinks nobody reads, and took a pointer for one to the field and what follows it.
use std::hint::black_box as bb;
use std::mem::offset_of;

#[repr(C)]
struct Node {
    key: u64,
    seen: u32,
    tag: u8,
    link: u64,
}

/// What is read through a pointer to the link: the fields before it, and the link.
#[inline(never)]
fn visit(link: *mut u64) -> u64 {
    let n = unsafe { &mut *link.cast::<u8>().sub(offset_of!(Node, link)).cast::<Node>() };
    n.seen += bb(1);
    1_000_000 * u64::from(n.seen) + 10_000 * u64::from(n.tag) + n.key + n.link
}

fn node(key: u64) -> Node {
    Node { key, seen: 0, tag: 8, link: 7 }
}

#[inline(never)]
fn raw(k: u64) -> [u64; 3] {
    let mut n = Node { key: k, seen: 0, tag: 8, link: 7 };
    let link = &raw mut n.link;
    let a = visit(link);
    n.key += 100;
    let b = visit(link);
    n.key += 200;
    n.tag = 1;
    [a, b, visit(link)]
}

#[inline(never)]
fn by_a_cast(k: u64) -> [u64; 2] {
    let mut n = Node { key: k, seen: 0, tag: 8, link: 7 };
    let link = &mut n.link as *mut u64;
    let a = visit(link);
    n.key += 100;
    [a, visit((&mut (n.link)) as *mut u64)]
}

struct Entry {
    link: *mut u64,
}

#[inline(never)]
fn by_the_type(k: u64) -> [u64; 4] {
    let mut n = Node { key: k, seen: 0, tag: 8, link: 7 };
    let link: *mut u64 = &mut n.link;
    let a = visit(link);
    n.key += 100;
    let b = visit(&mut n.link);
    n.key += 100;
    let e = Entry { link: &mut (n.link) };
    n.key += 100;
    let c = visit(e.link);
    n.key += 100;
    let last = if bb(true) { &mut n.link } else { std::ptr::null_mut() };
    [a, b, c, visit(last)]
}

#[inline(never)]
fn from_a_call(k: u64) -> u64 {
    let mut n = node(k);
    n.tag += 1;
    visit(&raw mut n.link)
}

#[inline(never)]
fn in_a_loop(k: u64) -> u64 {
    let mut n = Node { key: k, seen: 0, tag: 8, link: 7 };
    let link = &raw mut n.link;
    let mut sum = 0;
    for i in 0..bb(5) {
        n.key += i;
        sum += visit(link);
    }
    sum
}

#[inline(never)]
fn sum_back(p: *const u32, n: usize) -> u32 {
    (0..n).map(|k| unsafe { *p.sub(k) }).sum()
}

/// Elements of an array behind other fields, at an index known only at run time.
#[inline(never)]
fn element(k: u32, i: usize) -> [u32; 3] {
    #[repr(C)]
    struct Row {
        first: u32,
        second: u32,
        cells: [u32; 4],
    }
    let mut r = Row { first: k, second: 2 * k, cells: [1, 2, 3, 4] };
    let p = &raw const r.cells[i];
    let a = sum_back(p, i + 3);
    r.first = 1000;
    let b = sum_back(&r.cells[i], i + 1);
    r.second = 5000;
    [a, b, sum_back(&mut r.cells[bb(1)] as *mut u32, 4)]
}

#[inline(never)]
fn in_a_tuple(k: u32) -> u32 {
    let mut t = ([k, k + 1], k + 2);
    t.0[1] *= 10;
    let last = std::ptr::addr_of!(t.1);
    let in_front = offset_of!(([u32; 2], u32), 1) >= 8;
    t.0[0] += 5;
    // (Where a tuple's fields are is up to the compiler.)
    if in_front { sum_back(last, 3) } else { t.0[0] + t.0[1] + t.1 }
}

#[inline(never)]
fn in_a_closure(k: u64) -> u64 {
    let f = move |tag: u8| {
        let mut n = Node { key: k, seen: 0, tag, link: 7 };
        n.key *= 2;
        visit(&raw mut n.link)
    };
    f(1) + f(bb(2))
}

fn main() {
    for k in [6, 50] {
        println!("{:?} {:?}", raw(bb(k)), by_a_cast(bb(k)));
        println!("{:?} {}", by_the_type(bb(k)), from_a_call(bb(k)));
        println!("{} {}", in_a_loop(bb(k)), in_a_closure(bb(k)));
        println!("{:?} {:?}", element(bb(k as u32), bb(0)), element(bb(k as u32), bb(3)));
        println!("{}", in_a_tuple(bb(k as u32)));
    }
}
