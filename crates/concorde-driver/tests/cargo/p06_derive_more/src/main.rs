use derive_more::{Add, AddAssign, Constructor, Deref, Display, From, Into, IsVariant, Mul, Not, Sum};

#[derive(Debug, Clone, Copy, PartialEq, Add, AddAssign, Mul, Sum, From, Into, Constructor, Display)]
#[display("({x}, {y})")]
struct P {
    x: i32,
    y: i32,
}

#[derive(Debug, Display, From, IsVariant)]
enum Ev {
    #[display("key {_0}")]
    Key(char),
    #[display("click at {x},{y}")]
    Click { x: u16, y: u16 },
    #[display("quit")]
    Quit,
}

#[derive(Debug, Deref, From, Not)]
struct Flag(bool);

#[derive(Deref, Debug)]
struct Name(#[deref] String);

fn main() {
    let a = P::new(1, 2);
    let mut b: P = (3, 4).into();
    b += a;
    println!("{} {} {:?}", a + b, b * 3, <(i32, i32)>::from(b));
    let s: P = vec![a, b, P::new(10, 10)].into_iter().sum();
    println!("{s}");
    for e in [Ev::from('q'), Ev::Click { x: 3, y: 9 }, Ev::Quit] {
        println!("{e} key={} quit={}", e.is_key(), e.is_quit());
    }
    let f = Flag(true);
    println!("{} {:?}", *f, !Flag(false));
    let n = Name("concorde".into());
    println!("{} {}", n.len(), n.to_uppercase());
}
