//@ edition: 2015
// Range patterns whose bounds are paths, global ones included (`::NUM1 ... ::m::NUM2`, a crate-root path in 2015):
// the parser took a global lower bound for a lone path pattern, the `...` after it was a parse error, and the body's
// arena was spliced with inconsistent subtree sizes (tests/ui binding/pat-ranges.rs: heap corruption; a smaller body
// ran as an empty `main`).
#![allow(ellipsis_inclusive_range_patterns)]

const NUM1: i32 = 10;

mod m {
    pub const NUM2: i32 = 16;
    pub const LOW: u8 = b'a';
}

struct W;
impl W {
    const MIN: i32 = -5;
    const MAX: i32 = 5;
}

fn class(x: i32) -> &'static str {
    match x {
        ::NUM1 ... ::m::NUM2 => "tens",
        ::W::MIN..=::W::MAX => "small",
        6 ... 9 => "upper",
        ::m::NUM2.. => "big",
        _ => "other",
    }
}

fn letter(c: u8) -> bool {
    if let ::m::LOW ..= b'z' = c { true } else { false }
}

fn main() {
    if let NUM1 ... m::NUM2 = 10 {} else { panic!() }
    if let ::NUM1 ... ::m::NUM2 = 11 {} else { panic!() }
    if let -13 ... -10 = 12 { panic!() } else {}
    if let NUM1 ..= m::NUM2 = 10 {} else { panic!() }
    if let ::NUM1 ..= ::m::NUM2 = 11 {} else { panic!() }
    if let -13 ..= -10 = 12 { panic!() } else {}
    for x in [-7, -5, 0, 5, 7, 10, 16, 17, 100] {
        println!("{} {}", x, class(x));
    }
    println!("{} {}", letter(b'q'), letter(b'Q'));
}
