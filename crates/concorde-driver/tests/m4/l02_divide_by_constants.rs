// Divisions by constants around -1 and the widths of the types, checked and not, in and out of loops.
use std::hint::black_box as bb;
macro_rules! family { ($name:ident, $t:ty, $u:ty, $($d:expr),*) => {
    #[inline(never)]
    fn $name(x: $t, y: $t) -> u64 {
        let mut h = 7u64;
        let mut put = |v: $t| h = (h ^ (v as u128 as u64) ^ ((v as u128 >> 64) as u64).rotate_left(9)).wrapping_mul(0x100_0000_01B3);
        $( let d: $t = $d;
           put(x.checked_div(d).unwrap_or(y)); put(x.checked_rem(d).unwrap_or(y));
           put(x.wrapping_div(d)); put(x.wrapping_rem(d)); put(x.overflowing_div(d).0);
           if x != <$t>::MIN { put(x / d); put(x % d); } )*
        let mut s = 0 as $t;
        for i in 0..5 { if x != <$t>::MIN { s = s.wrapping_add((x / -1).wrapping_mul(i)) } else { s = s.wrapping_sub(x.wrapping_div(3)) } }
        put(s);
        put(((x as $u) / (-1 as $t as $u)) as $t); put(((x as $u) % (-1 as $t as $u)) as $t);
        h
    }
} }
family!(d8, i8, u8, -1, 1, 7, -128, 127);
family!(d16, i16, u16, -1, 1, 255, 256, -32768);
family!(d32, i32, u32, -1, 1, 0xFFFF, -7, i32::MIN);
family!(d64, i64, u64, -1, 1, 0xFFFF_FFFF, -0x8000_0000, i64::MIN);
family!(d128, i128, u128, -1, 1, 0xFFFF_FFFF_FFFF_FFFF, -0x8000_0000_0000_0000, 1 << 64, i128::MIN);
#[inline(never)]
fn sum(v: &[i32], d: i32) -> i32 { v.iter().map(|x| x.checked_div(d).unwrap_or(1)).fold(0, i32::wrapping_add) }
fn main() {
    macro_rules! all { ($f:ident, $t:ty) => { for x in [<$t>::MIN, <$t>::MIN + 1, -2, -1, 0, 1, 2, 77, <$t>::MAX - 1, <$t>::MAX] { println!("{} {x} {}", stringify!($f), $f(bb(x), bb(3))); } } }
    all!(d8, i8); all!(d16, i16); all!(d32, i32); all!(d64, i64); all!(d128, i128);
    let v: Vec<i32> = (0..100).map(|i| if i % 9 == 0 { i32::MIN } else { i * 1_000_003 }).collect();
    println!("{} {} {}", sum(bb(&v), bb(-1)), sum(bb(&v), bb(0)), sum(bb(&v), bb(5)));
}
