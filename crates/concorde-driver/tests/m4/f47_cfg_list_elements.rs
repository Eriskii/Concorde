// `#[cfg]` on an element of a tuple, an array or an argument list strips that element, not the list (TYPES.md rule
// 331): `(#[cfg(false)] 1, 2)` is `(2,)` (the whole tuple was stripped, leaving a `let` without initializer).
#![allow(unused)]

fn three(a: u32, b: u32) -> u32 {
    a * 10 + b
}

fn main() {
    let t = (#[cfg(false)] 1, #[cfg(not(FALSE))] 2);
    println!("{:?}", t);
    let r = &(#[cfg(false)] 1, 2);
    println!("{:?}", r);
    let u = (1, #[cfg(false)] 3, 4);
    println!("{:?}", u);
    let a = [#[cfg(false)] 1, 2, 6];
    println!("{:?}", a);
    let e: [(); 0] = [#[cfg(false)] ()];
    println!("{}", e.len());
    println!("{}", three(4, #[cfg(false)] 9, 5));
    let s = String::from("x");
    let c = s.clone(#[cfg(false)] undefined);
    println!("{c}");
    let () = (#[cfg(false)] 341,);
    assert_eq!((#[cfg(false)] 1, #[cfg(not(FALSE))] 2), (2,));
}
