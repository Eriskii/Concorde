// Paths through `Self` and type aliases: `Self::A` and `Alias::B` as values and constructors, `Self::B(n)` and
// `Self { x, .. }` / `Self(a, _)` patterns.
#[derive(Debug, Clone, Copy, PartialEq)]
enum K { A, B(u8), C }
impl K {
    fn new(x: u8) -> Self {
        if x == 0 { Self::A } else if x == 1 { Self::B(7) } else { Self::C }
    }
}
struct U;
impl U { fn make() -> Self { Self } }
fn main() {
    println!("{:?} {:?} {:?}", K::new(0), K::new(1), K::new(2));
    let _u = U::make();
    let f = K::B;
    println!("{:?}", f(3));
    extra();
    main2();
}
impl K {
    fn is_a(&self) -> bool { matches!(self, Self::A) }
    fn tag(self) -> u8 { match self { Self::A => 1, Self::B(n) => n, Self::C => 3 } }
}
type Alias = K;
fn extra() {
    println!("{} {} {}", K::A.is_a(), K::B(9).tag(), Alias::C.tag());
    let g = Alias::B;
    println!("{:?}", g(4));
}
struct P { x: i32, y: String }
struct T<A>(A, u8);
impl P {
    fn parts(self) -> (i32, String) { let Self { x, y } = self; (x, y) }
    fn sum(&self) -> i32 { match self { Self { x, .. } if *x > 0 => *x, Self { x, y } => *x - y.len() as i32 } }
}
impl<A: Copy + std::fmt::Debug> T<A> {
    fn first(&self) -> A { let Self(a, _) = self; *a }
    fn show(&self) -> String { match *self { Self(a, b) => format!("{:?}/{}", a, b) } }
}
fn main2() {
    let p = P { x: 3, y: "ab".to_string() };
    println!("{}", p.sum());
    let q = P { x: -1, y: "abcd".to_string() };
    println!("{}", q.sum());
    println!("{:?}", p.parts());
    let t = T(1.5f32, 7);
    println!("{} {}", t.first(), t.show());
}
