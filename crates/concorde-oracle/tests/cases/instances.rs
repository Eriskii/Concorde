// Trait-method resolution on concrete types: impl method, default method, blanket impl, generic call,
// trait object, closure, fn pointer, builtin Clone, associated types.
trait Speak {
    fn speak(&self) -> u32;
    fn twice(&self) -> u32 {
        self.speak() * 2
    }
}

struct Dog;
impl Speak for Dog {
    fn speak(&self) -> u32 {
        1
    }
}

struct Cat;
impl Speak for Cat {
    fn speak(&self) -> u32 {
        2
    }
    fn twice(&self) -> u32 {
        20
    }
}

trait Name {
    fn name(&self) -> usize;
}
// Blanket impl.
impl<T: Speak> Name for T {
    fn name(&self) -> usize {
        self.speak() as usize + 100
    }
}

trait Conv<T> {
    type Out;
    fn conv(&self, t: T) -> Self::Out;
}
impl Conv<u8> for Dog {
    type Out = u64;
    fn conv(&self, t: u8) -> u64 {
        t as u64
    }
}
impl Conv<char> for Dog {
    type Out = String;
    fn conv(&self, t: char) -> String {
        t.to_string()
    }
}

fn generic<S: Speak, C: Conv<u8>>(s: &S, c: &C) -> (u32, C::Out) {
    (s.twice(), c.conv(7))
}

fn apply<F: Fn(u32) -> u32>(f: F) -> u32 {
    f(3)
}

// An async closure passed as `AsyncFn`; the future is dropped unpolled.
fn run_async<F: AsyncFn(u32) -> u32>(f: F) {
    let _unpolled = f(1);
}

#[derive(Clone)]
struct Pair(u8, i32);

fn main() {
    let d = Dog;
    let c = Cat;
    let dynd: &dyn Speak = &c;
    let (a, b) = generic(&d, &d);
    let k = apply(|x| x + a);
    let v = vec![1i32, 2, 3];
    let sum: i32 = v.iter().map(|x| x + 1).sum();
    let p = Pair(1, 2).clone();
    let words = ["a".to_string(), "b".to_string()].iter().cloned().collect::<Vec<String>>();
    println!("{} {} {} {} {} {} {} {}", d.twice(), c.twice(), dynd.speak(), b, d.conv('x'), d.name(), k, sum + p.1);
    // A closure coerced to a fn pointer, cloned: builtin Clone for `fn(u32) -> u32` (a shim, no impl).
    let fp: fn(u32) -> u32 = |x| x + 1;
    let fp2 = fp.clone();
    run_async(async |x| x + a);
    println!("{} {}", words.len(), fp2(1));
}
