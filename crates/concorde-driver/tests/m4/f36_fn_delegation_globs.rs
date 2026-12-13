// Glob fn delegation (tests/ui delegation/*): `reuse prefix::* { target }` in an impl delegates every fn of the
// trait the impl does not define itself (a list's or glob's callee without `self` drops the target), and `reuse impl
// Trait for T { target }` is `impl Trait for T { reuse Trait::* { target } }`. In a trait impl the target maps every
// argument whose type in the trait item mentions `Self`, its statements run once per mapped argument, and an output
// that mentions `Self` is `From::from(Self(call))`.
#![feature(fn_delegation)]
#![allow(incomplete_features, dead_code)]

trait Shape: Sized {
    fn area(&self) -> u32;
    fn grow(&mut self) -> u32 {
        0
    }
    fn into_area(self) -> u32;
    fn unit() -> Square {
        Square(1)
    }
    fn twice(x: u32) -> u32 {
        x * 2
    }
}

#[derive(Debug, PartialEq)]
struct Square(u32);
impl Shape for Square {
    fn area(&self) -> u32 {
        self.0 * self.0
    }
    fn grow(&mut self) -> u32 {
        self.0 += 1;
        self.0
    }
    fn into_area(self) -> u32 {
        self.0 * self.0 + 1000
    }
}

// A glob through a qualified path; `grow` is written by hand.
struct Framed(Box<Square>);
impl Shape for Framed {
    reuse <Square as Shape>::* {
        println!("target of Framed");
        self.0
    }
    fn grow(&mut self) -> u32 {
        77
    }
}

// Two globs from other traits fill one impl.
mod parts {
    pub trait Left {
        fn left(&self) -> u8;
    }
    pub trait Right {
        fn right(&self) -> u8;
    }
    impl Left for u8 {
        fn left(&self) -> u8 {
            *self + 1
        }
    }
    impl Right for u8 {
        fn right(&self) -> u8 {
            *self + 2
        }
    }
}
trait Both {
    fn left(&self) -> u8;
    fn right(&self) -> u8;
}
impl Both for u8 {
    reuse parts::Left::*;
    reuse parts::Right::*;
}

// `reuse impl` with `Self` in arguments and the output, and the target's statements once per mapped argument.
trait Add2 {
    fn add2(self, other: Self) -> Self;
    fn sum3(&self, a: &Self, k: u8) -> u64;
}
impl Add2 for u64 {
    fn add2(self, other: u64) -> u64 {
        self + other
    }
    fn sum3(&self, a: &u64, k: u8) -> u64 {
        *self + *a + k as u64
    }
}
#[derive(Debug, PartialEq)]
struct W(u64);
reuse impl Add2 for W {
    println!("map {self:?}");
    self.0
}

// The output through a box: the callee's `Box<u64>` is the field, `From<B> for Box<B>` the rest; the arguments
// reach `u64` through the box (by value, by reference).
trait Grow {
    fn grow_by(self, other: &Self) -> Box<Self>;
}
impl Grow for u64 {
    fn grow_by(self, other: &u64) -> Box<u64> {
        Box::new(self * 10 + *other)
    }
}
#[derive(Debug)]
struct B(Box<u64>);
reuse impl Grow for B {
    *self.0
}

// A target that is a macro call.
macro_rules! inner {
    ($s:ident) => {
        &$s.0
    };
}
struct M(Square);
impl Shape for M {
    reuse Shape::{area} { inner!(self) }
    fn into_area(self) -> u32 {
        0
    }
}

fn main() {
    let mut f = Framed(Box::new(Square(3)));
    println!("{} {}", f.area(), f.grow());
    println!("{:?} {}", Framed::unit(), Framed::twice(21));
    println!("{}", f.into_area());
    println!("{} {}", 5u8.left(), 5u8.right());
    println!("{:?}", W(2).add2(W(5)));
    println!("{}", W(1).sum3(&W(10), 3));
    println!("{:?}", B(Box::new(4)).grow_by(&B(Box::new(7))));
    let m = M(Square(6));
    println!("{}", m.area());
}
