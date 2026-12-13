// Overloaded indexing selects `Index<?I>` with a fresh `?I` and coerces the index to it (TYPES.md rule 321): an
// integer literal indexing a type with only `Index<isize>`, a fn item indexing a type with `Index<fn()>`, through
// autoderef and in a field; `Vec` and slices keep `usize`.
use std::ops::{Index, IndexMut};

struct Foo {
    x: isize,
    y: isize,
}

impl Index<isize> for Foo {
    type Output = isize;
    fn index(&self, z: isize) -> &isize {
        if z == 0 { &self.x } else { &self.y }
    }
}

impl IndexMut<isize> for Foo {
    fn index_mut(&mut self, z: isize) -> &mut isize {
        if z == 0 { &mut self.x } else { &mut self.y }
    }
}

fn bar() {}
static UNIT: u8 = 7;
struct S;
impl Index<fn()> for S {
    type Output = u8;
    fn index(&self, f: fn()) -> &u8 {
        f();
        &UNIT
    }
}

struct Wrap {
    foo: Foo,
}

fn main() {
    let mut f = Foo { x: 1, y: 2 };
    println!("{} {}", f[0], f[1]);
    f[0] = 3;
    f[-1] += 10;
    println!("{} {}", f[0], f[1]);
    let r = &mut f;
    r[1] = 40;
    let b = Box::new(r);
    println!("{} {}", b[0], b[1]);
    let w = Wrap { foo: Foo { x: 5, y: 6 } };
    println!("{}", w.foo[1] + w.foo[0]);
    println!("{}", S[bar]);
    let v = vec![10, 20, 30];
    println!("{} {:?}", v[2], &v[..2]);
}
