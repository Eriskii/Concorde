// Narrow integers cross `extern "C"` calls the way C compilers count on: whoever passes or returns one extends it to 32
// bits. A C function is played by one that takes (or a C caller by a pointer that returns) all 32 bits: the pointers'
// types differ from the functions' only there, and `black_box` keeps the optimizer from seeing it.
use std::hint::black_box as bb;
use std::mem::transmute;

#[inline(never)]
extern "C" fn whole(x: u32) -> u32 {
    x
}
#[inline(never)]
extern "C" fn whole_4(_: u32, _: u32, _: u32, x: u32) -> u32 {
    x
}
type Whole = extern "C" fn(u32) -> u32;
type Whole4 = extern "C" fn(u32, u32, u32, u32) -> u32;

#[inline(never)]
fn args(u8f: extern "C" fn(u8) -> u32, u16f: extern "C" fn(u16) -> u32, a: u8, b: u8, c: u16) -> [u32; 7] {
    [
        u8f(a.wrapping_add(b)),
        u8f(a << 3),
        u8f(!a),
        u8f(a.wrapping_neg()),
        u8f((c.wrapping_mul(c)) as u8),
        u16f(c.wrapping_mul(c)),
        u16f((a as u16).wrapping_sub(c)),
    ]
}
#[inline(never)]
fn signed(i8f: extern "C" fn(i8) -> u32, i16f: extern "C" fn(i16) -> u32, a: i8, c: i16) -> [i32; 4] {
    [
        i8f(a.wrapping_add(a)) as i32,
        i8f(a.wrapping_neg()) as i32,
        i16f(c.wrapping_mul(3)) as i32,
        i16f(a as i16 - c) as i32,
    ]
}
#[inline(never)]
fn last(f: extern "C" fn(u8, u8, u8, u8) -> u32, a: u8) -> u32 {
    f(a, a, a, a.wrapping_mul(7))
}
#[inline(never)]
fn boolean(f: extern "C" fn(bool) -> u32, a: u8, b: u8) -> u32 {
    f(a < b) + 2 * f((a & b) != 0)
}

#[inline(never)]
extern "C" fn ret_u8(a: u8, b: u8) -> u8 {
    a.wrapping_add(b)
}
#[inline(never)]
extern "C" fn ret_u16(a: u16, b: u16) -> u16 {
    a.wrapping_mul(b)
}
#[inline(never)]
extern "C" fn ret_i8(a: i8, b: i8) -> i8 {
    a.wrapping_add(b)
}
#[inline(never)]
extern "C" fn ret_i16(a: i16, b: i16) -> i16 {
    a.wrapping_sub(b)
}
#[inline(never)]
fn inner(a: u8, b: u8) -> u8 {
    a.wrapping_mul(b)
}
/// Its result comes from a Rust function, which may leave anything above the 8 bits.
#[inline(never)]
extern "C" fn ret_of_call(a: u8, b: u8) -> u8 {
    inner(a, b)
}
#[repr(transparent)]
struct Small(i8);
#[inline(never)]
extern "C" fn ret_wrapped(a: i8) -> Small {
    Small(a.wrapping_add(100))
}

fn main() {
    let w = bb(whole as Whole);
    let (a, b, c) = (bb(200u8), bb(100u8), bb(1000u16));
    // SAFETY (all of them): as above; each pair agrees on the registers it uses.
    unsafe {
        println!("{:?}", args(transmute::<Whole, extern "C" fn(u8) -> u32>(w), transmute::<Whole, extern "C" fn(u16) -> u32>(w), a, b, c));
        println!("{:?}", signed(transmute::<Whole, extern "C" fn(i8) -> u32>(w), transmute::<Whole, extern "C" fn(i16) -> u32>(w), bb(100), bb(20000)));
        println!("{}", last(transmute::<Whole4, extern "C" fn(u8, u8, u8, u8) -> u32>(bb(whole_4 as Whole4)), a));
        println!("{}", boolean(transmute::<Whole, extern "C" fn(bool) -> u32>(w), a, b));
        let f = bb(transmute::<extern "C" fn(u8, u8) -> u8, extern "C" fn(u8, u8) -> u32>(ret_u8));
        let g = bb(transmute::<extern "C" fn(u16, u16) -> u16, extern "C" fn(u16, u16) -> u32>(ret_u16));
        let h = bb(transmute::<extern "C" fn(i8, i8) -> i8, extern "C" fn(i8, i8) -> i32>(ret_i8));
        let i = bb(transmute::<extern "C" fn(i16, i16) -> i16, extern "C" fn(i16, i16) -> i32>(ret_i16));
        let j = bb(transmute::<extern "C" fn(u8, u8) -> u8, extern "C" fn(u8, u8) -> u32>(ret_of_call));
        let k = bb(transmute::<extern "C" fn(i8) -> Small, extern "C" fn(i8) -> i32>(ret_wrapped));
        println!("{} {} {} {} {} {}", f(a, b), g(c, c), h(100, 100), i(-30000, 5000), j(a, b), k(bb(100)));
    }
}
