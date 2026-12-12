// Calls through `&fn(..)` (and `&&fn`, `Box<fn>`) coerce their arguments to the fn pointer's inputs (`&String` to
// `&str`); a by-value `rest @ ..` of an array is an array of the remaining elements (moved, dropped once); a fn item
// in a tuple of an array literal after the first element is coerced to the fn pointer the first one set.
struct D(u8);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn show(s: &str) -> usize {
    println!("{s}");
    s.len()
}
fn twice(f: &fn(&str) -> usize, s: &String) -> usize {
    f(s) + (*f)(s)
}
fn f() {
    println!("f");
}
fn g() {
    println!("g");
}
fn h(x: u8) -> u8 {
    x + 1
}
fn k(x: u8) -> u8 {
    x * 2
}

fn main() {
    let fp: fn(&str) -> usize = show;
    let s = String::from("hello");
    println!("{}", twice(&fp, &s));
    let gg = &&fp;
    println!("{}", gg(&s));
    let b: Box<fn(&str) -> usize> = Box::new(show);
    println!("{}", b(&s));
    let cl = |x: &str| x.len() * 10;
    let rc = &cl;
    println!("{}", rc(&s));

    let a = [D(1), D(2), D(3), D(4)];
    let [first, rest @ ..] = a;
    println!("first {} rest {}", first.0, rest.len());
    let c = move || {
        let [x, y, ..] = &rest;
        println!("{} {}", x.0, y.0);
    };
    c();
    drop(c);
    let [.., last] = [D(7), D(8)];
    println!("last {}", last.0);

    let t = [("a", f as fn()), ("b", g)];
    for (n, p) in t.iter() {
        print!("{n}: ");
        p();
    }
    let u: [(u8, fn(u8) -> u8); 2] = [(1, h), (2, k)];
    for (x, p) in u {
        println!("{}", p(x));
    }
    let v = vec![(h as fn(u8) -> u8, 3u8), (k, 4)];
    println!("{:?}", v.iter().map(|(p, x)| p(*x)).collect::<Vec<_>>());
}
