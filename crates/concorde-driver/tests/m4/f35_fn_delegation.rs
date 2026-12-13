// Fn delegation (tests/ui delegation/*): `reuse path [as name] [{ target }]` and `reuse prefix::{a, b as c}` as
// items of modules, traits, inherent and trait impls and blocks. The signature is the callee's (in a trait impl, the
// implemented item's), its parameters the path leaves open become the delegated fn's own (a trait method's `Self` too,
// outside traits and impls); the target block's statements run first and its tail is the first argument, a method
// receiver (autoderef, autoref) when the callee takes `self`, with the callee alone as candidate.
#![feature(fn_delegation)]
#![allow(incomplete_features, dead_code)]

use std::rc::Rc;

struct Noisy(&'static str);
impl Drop for Noisy {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

mod to_reuse {
    pub fn add_one(x: i32) -> i32 {
        x + 1
    }
    pub fn pair<T, U>(x: U, y: T) -> (T, U) {
        (y, x)
    }
    pub fn mul(a: i32, b: i32) -> i32 {
        println!("mul {a} {b}");
        a * b
    }
}

reuse to_reuse::add_one;
reuse to_reuse::pair as swapped;
reuse to_reuse::{add_one as inc, mul};

trait Shape {
    fn area(&self) -> u32;
    fn name(&self) -> String {
        "shape".to_string()
    }
    fn scaled(&self, k: u32) -> u32 {
        self.area() * k
    }
    fn make(x: u32) -> u32 {
        x * 10
    }
    fn grow(&mut self) -> u32;
    fn take(self) -> u32
    where
        Self: Sized;
}

#[derive(Clone)]
struct Square(u32);
impl Shape for Square {
    fn area(&self) -> u32 {
        self.0 * self.0
    }
    fn grow(&mut self) -> u32 {
        self.0 += 1;
        self.0
    }
    fn take(self) -> u32 {
        self.0
    }
}

impl Square {
    // An inherent `area` that a delegation must not pick over the trait's.
    fn area(&self) -> u32 {
        999
    }
}

struct Framed(Square, &'static str);
impl Shape for Framed {
    reuse Shape::{area, scaled, grow} { self.0 }
    reuse Shape::name {
        let _n = Noisy("name target");
        println!("in target");
        self.0
    }
    reuse <Square as Shape>::make;
    reuse Shape::take { self.0 }
}

// The target's value is a receiver: through `Rc` and `Box` (autoderef), borrowed (autoref).
struct Deep(Rc<Box<Square>>);
impl Deep {
    reuse Shape::area as deep_area { self.0 }
    reuse <Square as Shape>::scaled { self.0 }
}

// A trait's delegations: `Self` is the trait's.
trait Labeled: Shape {
    reuse Shape::area as label_area;
    reuse <Self as Shape>::make as label_make;
    reuse to_reuse::add_one as label_inc;
}
impl Labeled for Square {}

// Generics: a trait method delegated outside a trait gets a `Self` parameter of its own; given arguments are not
// parameters; a trait impl passes its item's parameters on to the callee.
trait Conv<T> {
    fn conv<U: std::fmt::Debug>(&self, _t: T, u: U) -> String {
        format!("{:?}", u)
    }
}
impl<T> Conv<T> for u8 {}
reuse Conv::conv as conv_free;
reuse Conv::<i32>::conv::<&'static str> as conv_given;

trait Gen {
    fn gen_it<A: std::fmt::Debug, B: Default + std::fmt::Debug>(&self, a: A) -> String;
}
mod gen_impl {
    pub fn gen_it<X: std::fmt::Debug, Y: Default + std::fmt::Debug>(_s: &super::Square, x: X) -> String {
        format!("{:?} {:?}", x, Y::default())
    }
}
impl Gen for Square {
    reuse gen_impl::gen_it;
}

// A delegation to a delegation, and in statement position.
reuse swapped as swapped_again;

fn main() {
    println!("{}", add_one(41));
    println!("{:?}", swapped(1u8, "a"));
    println!("{}", inc(9));
    println!("{}", mul(6, 7));
    let mut f = Framed(Square(3), "f");
    println!("{} {} {}", f.area(), f.scaled(2), f.name());
    println!("{} {}", f.grow(), f.area());
    println!("{}", Framed::make(4));
    println!("{}", f.take());
    let d = Deep(Rc::new(Box::new(Square(5))));
    println!("{} {}", d.deep_area(), d.scaled(3));
    let s = Square(2);
    println!("{} {} {}", s.label_area(), Square::label_make(7), Square::label_inc(1));
    println!("{}", conv_free(&7u8, 1i64, "x"));
    println!("{}", conv_given(&7u8, 1, "y"));
    println!("{}", conv_free::<u8, (), _>(&7u8, (), vec![1, 2]));
    println!("{}", s.gen_it::<char, u16>('c'));
    println!("{:?}", swapped_again(true, 'z'));
    {
        fn local(x: u32) -> u32 {
            x * 3
        }
        reuse local as tripled;
        reuse to_reuse::mul as local_mul { let _n = Noisy("local target"); self + 1 }
        println!("{}", tripled(5));
        println!("{}", local_mul(1, 5));
    }
}
