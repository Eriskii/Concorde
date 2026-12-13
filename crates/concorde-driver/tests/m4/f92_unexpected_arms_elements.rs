// What a `let` without a type passes on is no expectation: the arms of an `if` / `match` it initializes, their block
// tails and the first element of an array there are checked without one (rustc's `NoExpectation`), so
// `let [b] = if c { [Box::new(E::A)] } else { [..] };` makes `b` a `Box<E>` in the first phase. The elements waited for
// an expected element type that never came, and a later `h(b)` against `Box<dyn Tr>` decided it first (a false type
// error). Found by the fuzzer (seed 1186).
use std::fmt::Debug;

trait Tr: Debug {
    fn name(&self) -> String;
}

#[derive(Debug, Clone)]
enum E {
    A,
    B(u32),
}

impl Tr for E {
    fn name(&self) -> String {
        format!("E {:?}", self)
    }
}

impl Drop for E {
    fn drop(&mut self) {
        println!("drop {:?}", self);
    }
}

fn h(p: Box<dyn Tr>) -> String {
    p.name()
}

fn main() {
    let k = std::env::args().count();
    let [b] = if k > 5 { [Box::new(E::A)] } else { [Box::new(E::B(1))] };
    println!("{}", h(b));
    let (x, [y, z]) = match k {
        0 => (Box::new(E::B(2)), [Box::new(E::A), Box::new(E::B(3))]),
        _ => { (Box::new(E::B(4)), [Box::new(E::B(5)), Box::new(E::A)]) }
    };
    println!("{} {} {}", h(z), h(x), h(y));
    let ([p], q) = ({ [Box::new(E::B(6))] }, Box::new(E::B(7)));
    println!("{} {}", h(q), h(p));
}
