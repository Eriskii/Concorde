// Calls through trait objects: a smart-pointer receiver (`self: Box<Self>`, `self: Rc<Self>`) calls the vtable's fn
// with the data pointer; a literal (`&22`) unsized to `&dyn Tr` gets the vtable of its fallback type; a supertrait
// named twice with other arguments (`PartialEq<Foo> + PartialEq<Bar>`) has a vtable segment for each; a `Fn`
// supertrait called through the object.
use std::rc::Rc;

trait Shape {
    fn area(&self) -> i32;
    fn boxed(self: Box<Self>) -> i32;
    fn counted(self: Rc<Self>) -> i32;
}

struct Sq(i32);

impl Shape for Sq {
    fn area(&self) -> i32 {
        self.0 * self.0
    }
    fn boxed(self: Box<Self>) -> i32 {
        self.0 + 1
    }
    fn counted(self: Rc<Self>) -> i32 {
        self.0 + 2
    }
}

trait Val {
    fn get(&self) -> i64;
}

impl Val for i32 {
    fn get(&self) -> i64 {
        *self as i64 * 10
    }
}

impl Val for f64 {
    fn get(&self) -> i64 {
        *self as i64 + 7
    }
}

struct Foo;
struct Bar;
trait Both: PartialEq<Foo> + PartialEq<Bar> {}
struct Two(bool);
impl PartialEq<Foo> for Two {
    fn eq(&self, _: &Foo) -> bool {
        self.0
    }
}
impl PartialEq<Bar> for Two {
    fn eq(&self, _: &Bar) -> bool {
        !self.0
    }
}
impl Both for Two {}

trait Call: Fn(i32) -> i32 {}
impl<T: Fn(i32) -> i32> Call for T {}

fn call(f: Box<dyn Call>) -> i32 {
    f(20)
}

fn main() {
    let s: Box<dyn Shape> = Box::new(Sq(3));
    println!("{}", s.area());
    println!("{}", s.boxed());
    let r: Rc<dyn Shape> = Rc::new(Sq(4));
    println!("{} {}", r.area(), r.clone().counted());
    let a: &dyn Val = &22;
    let b = 5;
    let c: &dyn Val = &b;
    let d: &dyn Val = &2.5;
    println!("{} {} {} {}", a.get(), c.get(), d.get(), Val::get(a));
    let t = &Two(true) as &dyn Both;
    println!("{} {}", *t == Foo, *t == Bar);
    println!("{}", call(Box::new(|x| x * 2 + 1)));
}
