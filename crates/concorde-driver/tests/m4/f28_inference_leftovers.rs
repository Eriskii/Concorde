// Inference variables that were left at lowering (TYPES.md rules 88-90): loop bodies checked against `()`, the
// output of `?` falling back like a diverging variable, a `try` block without a tail, generic arguments written in
// pattern paths, casts that coerce (`as fn(i32)`, `as &[_]`, `as _` into a raw pointer), a literal against a
// reference to a number, `Box::new(x)` unsized to `Box<dyn Trait<?T>>`; `${count}` depths (expander) and a by-value
// receiver through a temporary box (lowering).
#![feature(try_blocks, macro_metavar_expr)]
use std::fmt::Debug;

#[derive(Default, Debug)]
struct Foo<T>(T, T);

trait X<T> {
    fn get(&self) -> T;
}
struct F;
impl X<isize> for F {
    fn get(&self) -> isize {
        -7
    }
}
struct S<T> {
    f: Box<dyn X<T>>,
}

fn generic<T: Debug>(t: T) {
    println!("generic {t:?}");
}

const fn dangling<T>() -> *const T {
    std::ptr::NonNull::dangling().as_ptr() as _
}

fn result() -> Result<bool, ()> {
    Err(())?;
    Ok(true)
}

macro_rules! counts {
    ( $( [ $( $l:literal ),* ] ),* ) => {
        [ $( $( ${ignore($l)} ${index()}, ${len()}, )* ${count($l)}, ${index()}, ${len()}, )* ${count($l)} ]
    };
}

macro_rules! nested {
    ( $( { $( [ $( $i:ident )* ] )* } )* ) => {
        [ $( ${ignore($i)} ${count($i, 0)}, ${ignore($i)} ${count($i, 1)}, )* ${count($i)}, ${count($i, 1)}, ${count($i, 2)} ]
    };
}

fn main() {
    let mut n = 0;
    for _ in 0..3 {
        unsafe { std::mem::zeroed() }
    }
    while n < 2 {
        n += 1;
        ()
    }
    let r: Result<(), ()> = try {
        Err(())?;
    };
    println!("{n} {r:?} {:?}", result());

    let Foo::<i32>(a, b) = Default::default();
    let x = None::<u8>;
    let y = Some(8);
    if let None::<u8> = y {
        panic!();
    }
    println!("{a} {b} {x:?}");

    let t = generic as fn(i32);
    t(5);
    let small = [1, 2];
    let s: Vec<_> = (&small as &[_]).iter().map(|v| v * 3).collect();
    let p: *const u64 = dangling();
    println!("{s:?} {}", p.is_null());

    let mut sum = 0;
    for i in Vec::new() {
        sum += &i;
    }
    let mut s2 = 5;
    for i in vec![1u8, 2] {
        s2 += &i;
    }
    println!("{sum} {s2}");

    let w = S { f: Box::new(F) };
    println!("{}", w.f.get());

    println!("{:?}", counts!(["foo"], ["bar", "baz"]));
    println!("{:?}", nested!({ [a b] [c] } { [d e f] }));

    let v: Vec<i32> = Box::new(Box::new([1, 2])).into_iter().collect();
    let u: Vec<i32> = Box::new(Box::new(vec![4, 5])).into_iter().collect();
    println!("{v:?} {u:?}");
}
