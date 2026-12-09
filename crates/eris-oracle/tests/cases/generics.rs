// Signatures: traits with assoc items, impl headers, where clauses, const generics, lifetimes, dyn, fn pointers.
use std::fmt::Debug;

pub trait Shape: Debug {
    type Unit: Copy + Default;
    const SIDES: u32;
    fn area(&self) -> f64;
    fn name(&self) -> &'static str {
        "shape"
    }
}

#[derive(Debug)]
pub struct Rect<T = f64> {
    pub w: T,
    pub h: T,
}

#[repr(u8)]
pub enum Tok<'a> {
    Ident(&'a str),
    Num(i64),
    Eof = 7,
}

impl Shape for Rect {
    type Unit = f32;
    const SIDES: u32 = 4;
    fn area(&self) -> f64 {
        self.w * self.h
    }
}

impl<T: Copy + std::ops::Mul<Output = T>> Rect<T> {
    pub fn sq(&self) -> T {
        self.w * self.h
    }
    pub const fn unit() -> u8 {
        1
    }
}

pub fn apply<'a, F, const N: usize>(xs: &'a [u8; N], f: F, d: &dyn Debug) -> usize
where
    F: Fn(u8) -> u8 + 'a,
{
    xs.iter().map(|x| f(*x) as usize).sum::<usize>() + format!("{d:?}").len()
}

pub unsafe extern "C" fn cb(_x: *const u8, _y: *mut i16, _f: fn(&u8) -> bool) -> ! {
    loop {}
}

fn main() {
    let r = Rect { w: 2.0, h: 3.0 };
    println!("{}", apply(&[1, 2, 3], |x| x + 1, &r));
}
