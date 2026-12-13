// An implicit overloaded deref in a mutable place context is `DerefMut::deref_mut` (`&mut p.y`, `p.x += 3`, a field of
// it assigned), and so is an explicit `*b` scrutinee or initializer that a `ref mut` binding borrows (`match *b { ref
// mut n => .. }`, `let (ref mut z, ref a) = *y;`); they called `Deref::deref` (tests/ui overloaded-autoderef-count,
// overloaded_deref_with_ref_pattern).
use std::cell::Cell;
use std::ops::{Deref, DerefMut};

struct Counter<T> {
    imm: Cell<usize>,
    mutable: usize,
    value: T,
}

impl<T> Deref for Counter<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.imm.set(self.imm.get() + 1);
        &self.value
    }
}

impl<T> DerefMut for Counter<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.mutable += 1;
        &mut self.value
    }
}

#[derive(Debug)]
struct Point {
    x: isize,
    y: isize,
}

fn counts<T>(c: &Counter<T>) -> (usize, usize) {
    (c.imm.get(), c.mutable)
}

fn main() {
    let mut p = Counter { imm: Cell::new(0), mutable: 0, value: Point { x: 0, y: 0 } };
    let _ = p.x;
    println!("{:?}", counts(&p));
    let _ = &p.x;
    println!("{:?}", counts(&p));
    let _ = &mut p.y;
    println!("{:?}", counts(&p));
    p.x += 3;
    p.y = 7;
    println!("{:?}", counts(&p));
    let r = &mut p.y;
    *r += 1;
    println!("{:?} {:?}", counts(&p), p.value);

    let mut b = Counter { imm: Cell::new(0), mutable: 0, value: (1, 2) };
    match *b {
        (ref mut n, ref m) => *n += *m,
    }
    println!("{:?} {:?}", counts(&b), b.value);
    match *b {
        (ref n, ref m) => println!("{n} {m}"),
    }
    println!("{:?}", counts(&b));
    let (ref mut z, _) = *b;
    *z = 10;
    let ref w = *b;
    println!("{:?} {:?} {:?}", w, counts(&b), b.value);
    if let (ref mut q, 2) = *b {
        *q += 1;
    }
    println!("{:?} {:?}", counts(&b), b.value);
}
