//@ edition: 2015
// Bare trait objects (editions 2015 and 2018: a type path that names a trait is `dyn Trait`), in headers (the GPU
// lowering: `bare_trait_kids` in concorde-ty's kids.metal) and in bodies (`lower_bare_dyn`): `Option<&error::Error>`
// as autocfg's `Error::cause` returns it (it lowered to the error type, and num-traits' build script failed), boxed
// closures (`Box<FnMut(u32) -> u32>`), `&mut Iterator<Item = u32>`, `&for<'a> Fn(&'a str) -> &'a str`, an inherent
// impl on a bare trait object (`impl Shape { .. }`).
#![allow(deprecated, bare_trait_objects)]
use std::any::Any;
use std::error;
use std::fmt;
use std::fmt::Debug;

trait Shape {
    fn area(&self) -> f64;
}

struct Sq(f64);

impl Shape for Sq {
    fn area(&self) -> f64 {
        self.0 * self.0
    }
}

impl Shape {
    fn describe(&self) -> String {
        format!("area {}", self.area())
    }
}

#[derive(Debug)]
struct MyErr;

impl fmt::Display for MyErr {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "my error")
    }
}

impl error::Error for MyErr {
    fn description(&self) -> &str {
        "my error"
    }
    fn cause(&self) -> Option<&error::Error> {
        None
    }
}

#[derive(Debug)]
struct Wrapped(MyErr);

impl fmt::Display for Wrapped {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "wrapped")
    }
}

impl error::Error for Wrapped {
    fn cause(&self) -> Option<&error::Error> {
        Some(&self.0)
    }
}

struct Cb {
    f: Box<FnMut(u32) -> u32>,
}

trait Visitor {
    fn visit(&mut self, n: u32);
}

struct Count(u32);

impl Visitor for Count {
    fn visit(&mut self, n: u32) {
        self.0 += n;
    }
}

fn walk(v: &mut Visitor) {
    for i in 0..4 {
        v.visit(i);
    }
}

fn total(v: &[Box<Shape>]) -> f64 {
    v.iter().map(|s| s.area()).sum()
}

fn iter_sum(it: &mut Iterator<Item = u32>) -> u32 {
    let mut s = 0;
    while let Some(x) = it.next() {
        s += x;
    }
    s
}

fn hr(f: &for<'a> Fn(&'a str) -> &'a str) -> String {
    f("hey").to_string()
}

fn dbg(x: &Debug) -> String {
    format!("{:?}", x)
}

fn any_is(x: &Any) -> bool {
    x.is::<u32>()
}

fn chain(e: &error::Error) -> Vec<String> {
    let mut out = vec![e.to_string()];
    let mut cur = e.cause();
    while let Some(c) = cur {
        out.push(c.to_string());
        cur = c.cause();
    }
    out
}

fn main() {
    let v: Vec<Box<Shape>> = vec![Box::new(Sq(2.0)), Box::new(Sq(3.0))];
    println!("{}", total(&v));
    let mut it = vec![1u32, 2, 3].into_iter();
    println!("{}", iter_sum(&mut it));
    println!("{}", hr(&|s| s));
    println!("{}", dbg(&vec![1, 2]));
    println!("{} {}", any_is(&3u32), any_is(&"x"));
    let mut cb = Cb { f: Box::new(|x| x * 3) };
    println!("{}", (cb.f)(5));
    let mut c = Count(0);
    walk(&mut c);
    println!("{}", c.0);
    let s: &Shape = &Sq(1.0);
    println!("{}", s.describe());
    println!("{:?}", chain(&Wrapped(MyErr)));
    let e: Box<error::Error> = Box::new(MyErr);
    println!("{} {}", e, e.cause().is_none());
    let local: &Fn(u8) -> u8 = &|x| x + 1;
    println!("{}", local(41));
}
