// An impl with a more specific header specializes another only when it implies the other's where-clauses (rustc's
// specialization graph holds overlapping impls only): `impl Foo for Vec<Box<i32>>` is no child of `impl<T: MyCopy> Foo
// for Vec<T>` (`Box<i32>: MyCopy` does not hold), so `x.foo()` on a `Vec<_>` waits until `x.push(0_i32)` decides it
// (it took the `Box<i32>` impl and pushed an `i32` into a `Vec<Box<i32>>`; tests/ui
// method-two-trait-defer-resolution-2).
trait Foo {
    fn foo(&self) -> isize;
}

trait MyCopy {
    fn foo(&self) {}
}
impl MyCopy for i32 {}

impl<T: MyCopy> Foo for Vec<T> {
    fn foo(&self) -> isize {
        1
    }
}

impl Foo for Vec<Box<i32>> {
    fn foo(&self) -> isize {
        2
    }
}

fn call_foo_copy() -> isize {
    let mut x = Vec::new();
    let y = x.foo();
    x.push(0_i32);
    println!("{:?}", x);
    y
}

fn call_foo_other() -> isize {
    let mut x: Vec<_> = Vec::new();
    let y = x.foo();
    let z: Box<i32> = Box::new(5);
    x.push(z);
    println!("{:?}", x);
    y
}

fn main() {
    println!("{} {}", call_foo_copy(), call_foo_other());
}
