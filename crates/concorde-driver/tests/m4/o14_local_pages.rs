// Conditional stores into arrays of the frame that are larger than a page: nothing may keep an old value of them.
use std::hint::black_box;

#[inline(never)]
fn above(limit: u32, skew: usize) -> u64 {
    let mut a = [0u32; 3000];
    for (i, x) in a.iter_mut().enumerate() { *x = (i as u32).wrapping_mul(2_654_435_761) >> 20; }
    let first = a[1000];
    for x in &mut a[skew..] { if *x > limit { *x = limit; } }
    let mut s = first as u64;
    for (i, x) in a.iter().enumerate() { s = s.wrapping_mul(31) ^ (*x as u64 + i as u64); }
    s
}
#[inline(never)]
fn bytes(c: u8, skew: usize) -> u64 {
    let mut a = [0u8; 9001];
    for (i, x) in a.iter_mut().enumerate() { *x = (i * i >> 3) as u8; }
    let keep = [a[4095], a[4096], a[8191], a[8192]];
    for x in a[skew..].iter_mut() { if x.is_ascii_lowercase() { *x ^= c; } }
    for x in a[..9001 - skew].iter_mut().rev() { if *x < 32 { *x += 100; } }
    let now = [a[4095], a[4096], a[8191], a[8192]];
    a.iter().chain(&keep).chain(&now).fold(7, |s, x| (s ^ *x as u64).wrapping_mul(0x100_0000_01B3))
}
#[inline(never)]
fn two(flag: &[bool], v: f64) -> f64 {
    let (mut a, mut b) = ([1.5f64; 1100], [0.25f64; 1100]);
    for i in 0..flag.len().min(1100) { if flag[i] { a[i] = v; b[i] += a[i]; } }
    let mut s = 0.0;
    for i in 0..1100 { s = s * 0.99 + a[i] - b[i] * 0.5; }
    s
}
fn main() {
    let flag: Vec<bool> = (0..1100u32).map(|i| i.wrapping_mul(0x9E37_79B9) >> 30 == 1).collect();
    for skew in 0..40 {
        println!("{skew} {} {} {}", above(black_box(700 + skew as u32), skew), bytes(black_box(32), skew), two(black_box(&flag[skew..]), 3.5));
    }
}
