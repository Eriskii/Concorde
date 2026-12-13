// A closure's return type that an `Fn*` bound gives is its body's type when the bound's output is the caller's still
// unknown variable (rustc's expected signature, then a coercion to a variable): `gapply(x, |v| v)` with
// `F: FnOnce(T) -> R` makes `R` the body's type at once. The body waited for a return type nothing else gives, so the
// call's value was typed in the second phase, after `Box::new((*v).b.clone())` against `Box<dyn Tr>` had made the
// clone's type the object (a false type error). An argument block whose input no earlier argument and no expected
// output decides is typed by its tail likewise (`gapply({ let t = Box::new(..); t }, |v| v)`). Found by the fuzzer
// (seed 1050).
use std::fmt::Debug;

trait Tr: Debug {
    fn name(&self) -> String;
}

impl Tr for String {
    fn name(&self) -> String {
        format!("S:{}", self)
    }
}

#[derive(Debug)]
struct S1 {
    d: Box<dyn Tr>,
}

#[derive(Debug)]
struct S3 {
    b: String,
}

impl Drop for S3 {
    fn drop(&mut self) {
        println!("drop S3 {}", self.b);
    }
}

fn gapply<T, R, F: FnOnce(T) -> R>(x: T, f: F) -> R {
    f(x)
}

fn main() {
    let v = gapply(Box::new(S3 { b: "mn".into() }), |v| v);
    let s = S1 { d: Box::new((*v).b.clone()) };
    println!("{}", s.d.name());
    let w = gapply({ let t = Box::new(Box::new(S3 { b: "xy".into() })); t }, |v| v);
    let s2 = S1 { d: Box::new((*(*w)).b.clone()) };
    println!("{} {:?}", s2.d.name(), s);
    let n = gapply(3u8, |x| x as u32 + 1);
    let m = gapply(String::from("pq"), |x| Box::new(x));
    let o: Box<dyn Tr> = m;
    println!("{} {}", n, o.name());
}
