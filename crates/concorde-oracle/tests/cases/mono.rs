// Monomorphization: generic instantiation, trait objects, drop glue, closures, fn pointers.
trait Speak {
    fn speak(&self) -> u32;
}

struct Dog;
impl Speak for Dog {
    fn speak(&self) -> u32 {
        1
    }
}

struct Guard(u8);
impl Drop for Guard {
    fn drop(&mut self) {}
}

fn id<T>(x: T) -> T {
    x
}

fn call<F: Fn(u32) -> u32>(f: F) -> u32 {
    f(3)
}

fn via_ptr(f: fn(u32) -> u32) -> u32 {
    f(4)
}

fn main() {
    let a = id(5u32);
    let b = id("s");
    let d: &dyn Speak = &Dog;
    let g = Guard(1);
    let k = call(|x| x + a);
    let p = via_ptr(|x| x * 2);
    println!("{a} {b} {} {k} {p} {}", d.speak(), g.0);
}
