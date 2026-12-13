// A call in an expected position coerces an argument to the input its expected output gives (rustc's
// `expected_inputs_for_expected_output`): `h(gid(Some(gbox(D(5)))))` against `Option<Box<dyn Tr>>` makes `Some`'s
// argument a `Box<dyn Tr>`. `Some`'s `T` was the argument's `Box<D>`, and an 8-byte option was passed where a 16-byte
// one was read (SIGSEGV). Found by the fuzzer (`tools/fuzz`, seeds 90, 99).
trait Tr: std::fmt::Debug {
    fn name(&self) -> String;
}

#[derive(Debug)]
struct D(u32);

impl Tr for D {
    fn name(&self) -> String {
        format!("D{}", self.0)
    }
}

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

fn gid<T>(x: T) -> T {
    x
}

fn gbox<T>(x: T) -> Box<T> {
    Box::new(x)
}

fn h(p: Option<Box<dyn Tr>>) -> String {
    p.map_or(String::from("none"), |b| b.name())
}

fn v(p: Vec<Box<dyn Tr>>) -> usize {
    p.len()
}

#[derive(Debug)]
struct S {
    a: Option<Box<dyn Tr>>,
    b: (u8, Option<&'static dyn Tr>),
}

static SD: D = D(50);

fn main() {
    println!("{}", h(gid(Some(gbox(D(5))))));
    println!("{}", h(Some(gid(Box::new(D(6))))));
    println!("{}", v(vec![gbox(D(7)), Box::new(D(8))]));
    let s = S { a: gid(Some(gbox(D(9)))), b: (1, Some(&SD)) };
    println!("{:?}", s);
    let o: Option<Box<dyn Tr>> = gid(Some(Box::new(D(10))));
    println!("{:?}", o.map(|b| b.name()));
    let r: Result<Box<dyn Tr>, ()> = Ok(gbox(D(11)));
    println!("{:?}", r);
    // An unsized expected input (`Box<dyn Tr>` of `Box::new`'s output) decides nothing: the argument does.
    let b: Box<dyn Tr> = Box::new(gid(D(12)));
    println!("{}", b.name());
}
