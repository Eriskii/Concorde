// Unsizing coercions of user structs (`&S<T>` to `&S<dyn Tr>`, `Box<S<[T; N]>>` to `Box<S<[T]>>`, `Rc<[T; N]>` to
// `Rc<[T]>` through `RcInner`), an impl deciding the integer type of an unsized source (`[1, 2]` as `dyn Foo` with only
// `impl Foo for [u8; 2]`), objects that drop an auto trait, and `dyn Send` without a principal trait.
use std::rc::Rc;
use std::sync::Arc;

trait Foo {
    fn get(&self) -> u32;
}
impl Foo for [u8; 2] {
    fn get(&self) -> u32 {
        self[0] as u32 * 10 + self[1] as u32
    }
}

struct Bar<T: ?Sized>(T);
struct Holder<T: ?Sized> {
    tag: u16,
    items: T,
}
struct Noisy(u32);
impl Drop for Noisy {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn shed<'a>(x: &'a Bar<dyn Foo + Send + 'a>) -> &'a Bar<dyn Foo + 'a> {
    x
}

fn shed_arc(x: Arc<dyn Foo + Send>) -> Arc<dyn Foo> {
    x
}

fn main() {
    let r: &Bar<dyn Foo> = &Bar([1, 2]);
    println!("{}", r.0.get());
    let b: Box<Bar<dyn Foo + Send>> = Box::new(Bar([3, 4]));
    println!("{}", shed(&*b).0.get());
    let a: Arc<dyn Foo + Send> = Arc::new([5, 6]);
    println!("{}", shed_arc(a).get());
    let h: Box<Holder<[Noisy]>> = Box::new(Holder { tag: 7, items: [Noisy(1), Noisy(2)] });
    println!("{} {}", h.tag, h.items.len());
    drop(h);
    let rc: Rc<[i32]> = Rc::new([1, 2, 3]);
    println!("{:?} {}", rc, rc.len());
    {
        let _s: Rc<dyn Send> = Rc::new(Noisy(3));
    }
    let n: &Holder<Holder<dyn Foo>> = &Holder { tag: 8, items: Holder { tag: 9, items: [7, 8] } };
    println!("{} {} {}", n.tag, n.items.tag, n.items.items.get());
    println!("end");
}
