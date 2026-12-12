// Unsized structs: the offset of a `dyn` tail field is rounded up to the alignment in the vtable, and
// `size_of_val`/`align_of_val` of a struct with a slice or `dyn` tail follow rustc's `size_and_align_of_dst`.
use std::fmt::Debug;
use std::mem::{align_of_val, size_of_val};
use std::rc::Rc;

struct S<T: ?Sized> {
    a: u8,
    b: T,
}

#[repr(align(16))]
#[derive(Debug)]
struct A16(u64);

trait Tr: Debug {
    fn get(&self) -> u64;
}
impl Tr for A16 {
    fn get(&self) -> u64 {
        self.0
    }
}
impl Tr for u32 {
    fn get(&self) -> u64 {
        *self as u64
    }
}

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn main() {
    let x: &S<dyn Tr> = &S { a: 1, b: A16(42) };
    println!("{} {} {:?}", x.a, x.b.get(), &x.b);
    println!("{} {}", size_of_val(x), align_of_val(x));
    let y: &S<dyn Tr> = &S { a: 2, b: 7u32 };
    println!("{} {} {} {}", y.a, y.b.get(), size_of_val(y), align_of_val(y));
    let z: &S<[u16]> = &S { a: 3, b: [1, 2, 3] };
    println!("{} {:?} {} {}", z.a, &z.b, size_of_val(z), align_of_val(z));
    let n: &S<S<dyn Tr>> = &S { a: 4, b: S { a: 5, b: A16(9) } };
    println!("{} {} {} {} {}", n.a, n.b.a, n.b.b.get(), size_of_val(n), align_of_val(n));
    let r: Rc<[String]> = Rc::from(vec!["p".to_string(), "q".to_string()]);
    println!("{:?} {}", r, size_of_val(&*r));
    let bx: Box<S<dyn Debug>> = Box::new(S { a: 6, b: (D("tail"), A16(1)) });
    println!("{} {:?}", bx.a, size_of_val(&*bx));
    drop(bx);
    println!("end");
}

impl Debug for D {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "D({})", self.0)
    }
}
