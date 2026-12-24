// A pointer that is loaded from memory (so the optimizer knows it as a pointer) and stepped past the end of the
// address space. rustc prints `2 2 10 2`.
use std::hint::black_box;

struct Cursor {
    at: *const u8,
    end: *const u8,
}

#[inline(never)]
fn step(c: &mut Cursor) -> u32 {
    if c.at.is_null() {
        return 1;
    }
    let q = c.at.wrapping_add(1);
    c.end = q;
    if q.is_null() { 2 } else { 3 }
}

#[inline(never)]
fn step_addr(c: &mut Cursor) -> u32 {
    if c.at.is_null() {
        return 1;
    }
    let q = c.at.addr().wrapping_add(16);
    c.end = q as *const u8;
    if q == 0 { 2 } else { 3 }
}

#[inline(never)]
fn count(c: &Cursor) -> u32 {
    let (mut p, mut n) = (c.at, 0);
    while p != c.end && !p.is_null() && n < 1000 {
        n += 1;
        p = p.wrapping_add(1);
    }
    n
}

#[inline(never)]
fn step_big(c: &mut Cursor) -> u32 {
    let p = c.at as *const [u8; 24];
    if p.is_null() {
        return 1;
    }
    let q = p.wrapping_add(1);
    c.end = q as *const u8;
    if q.is_null() { 2 } else { 3 }
}

fn main() {
    let at = |back: usize| Cursor { at: black_box((usize::MAX - back) as *const u8), end: black_box(64 as *const u8) };
    println!("{} {} {} {}", step(&mut at(0)), step_addr(&mut at(15)), count(&at(9)), step_big(&mut at(23)));
}
