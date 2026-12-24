//! Loops and straight-line code that vectors can do, as they are commonly written.
#[path = "harness.rs"]
mod harness;
use harness::{Rng, Suite};
use std::hint::black_box as bb;

#[inline(never)]
fn fill_i32(a: &mut [i32], v: i32) { for x in a.iter_mut() { *x = v; } }
#[inline(never)]
fn iota(a: &mut [u32]) { for (i, x) in a.iter_mut().enumerate() { *x = i as u32 * 3 + 1; } }
#[inline(never)]
fn add_slices(d: &mut [i32], a: &[i32], b: &[i32]) { for i in 0..d.len() { d[i] = a[i] + b[i]; } }
#[inline(never)]
fn xor_bytes(d: &mut [u8], k: &[u8]) { d.iter_mut().zip(k).for_each(|(d, k)| *d ^= k); }
#[inline(never)]
fn sum_bytes(a: &[u8]) -> u64 { a.iter().map(|&x| x as u64).sum() }
#[inline(never)]
fn dot_i16(a: &[i16], b: &[i16]) -> i32 { a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum() }
#[inline(never)]
fn min_max(a: &[i32]) -> (i32, i32) { a.iter().fold((i32::MAX, i32::MIN), |(l, h), &x| (l.min(x), h.max(x))) }
#[inline(never)]
fn max_u64(a: &[u64]) -> u64 { let mut m = 0; for &x in a { if x > m { m = x; } } m }
#[inline(never)]
fn sad_u8(a: &[u8], b: &[u8]) -> u32 { a.iter().zip(b).map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs()).sum() }
#[inline(never)]
fn gray(rgba: &[u8], out: &mut [u8]) {
    for (p, o) in rgba.chunks_exact(4).zip(out) { *o = ((p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29) >> 8) as u8; }
}
#[inline(never)]
fn blend(d: &mut [u8], s: &[u8], a: u8) {
    for (d, s) in d.iter_mut().zip(s) { *d = ((*d as u16 * (255 - a) as u16 + *s as u16 * a as u16 + 127) / 255) as u8; }
}
#[inline(never)]
fn to_f32(a: &[u8], o: &mut [f32]) { for (o, &a) in o.iter_mut().zip(a) { *o = a as f32 / 255.0; } }
#[inline(never)]
fn to_u8(a: &[f32], o: &mut [u8]) { for (o, &a) in o.iter_mut().zip(a) { *o = (a * 255.0 + 0.5) as u8; } }
#[inline(never)]
fn clamp_f32(a: &mut [f32]) { for x in a { *x = x.clamp(0.25, 0.75); } }
#[inline(never)]
fn hypot2(x: &[f64], y: &[f64], o: &mut [f64]) { for ((o, x), y) in o.iter_mut().zip(x).zip(y) { *o = (x * x + y * y).sqrt(); } }
#[inline(never)]
fn reverse_u32(a: &mut [u32]) { a.reverse(); }
#[inline(never)]
fn prefix_sum(a: &mut [u32]) { let mut s = 0u32; for x in a { s = s.wrapping_add(*x); *x = s; } }
#[inline(never)]
fn deltas(a: &[i32], o: &mut [i32]) { for (o, w) in o.iter_mut().zip(a.windows(2)) { *o = w[1] - w[0]; } }
#[inline(never)]
fn any_eq(a: &[u32], v: u32) -> bool { a.iter().any(|&x| x == v) }
#[inline(never)]
fn position(a: &[u8], v: u8) -> Option<usize> { a.iter().position(|&x| x == v) }
#[inline(never)]
fn all_ascii_alnum(a: &[u8]) -> bool { a.iter().all(|c| c.is_ascii_alphanumeric()) }
#[inline(never)]
fn eq_slices(a: &[u32], b: &[u32]) -> bool { a == b }
#[inline(never)]
fn count_range(a: &[u8]) -> usize { a.iter().filter(|c| (b'0'..=b'9').contains(c)).count() }
#[inline(never)]
fn mul_u64(a: &[u64], k: u64) -> u64 { a.iter().fold(0u64, |s, &x| s.wrapping_add(x.wrapping_mul(k))) }
#[inline(never)]
fn relu_sum(a: &mut [f32], b: &[f32]) { for (a, b) in a.iter_mut().zip(b) { let v = *a + b; *a = if v > 0.0 { v } else { 0.0 }; } }
#[inline(never)]
fn cumulative_max(a: &[i64]) -> i64 { let mut best = i64::MIN; for w in a.chunks_exact(2) { best = best.max(w[0] - w[1]); } best }
#[inline(never)]
fn short_sums(a: &[i32], k: usize) -> i64 { a.chunks_exact(k).map(|c| c.iter().map(|&x| x as i64).sum::<i64>() ^ k as i64).fold(0, |a, b| a.wrapping_mul(3) ^ b) }
#[inline(never)]
fn short_xor(d: &mut [u8], k: usize) { let (x, y) = d.split_at_mut(4096); for (a, b) in x.chunks_exact_mut(k).zip(y.chunks_exact(k)) { for (a, b) in a.iter_mut().zip(b) { *a ^= *b; } } }

#[derive(Clone, Copy)]
struct V4 { x: f32, y: f32, z: f32, w: f32 }
#[inline(never)]
fn quat_mul(a: &[V4], b: &[V4], o: &mut [V4]) {
    for ((a, b), o) in a.iter().zip(b).zip(o) {
        *o = V4 {
            x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        };
    }
}
#[inline(never)]
fn vec4_axpy(a: &mut [V4], b: &[V4], k: f32) {
    for (a, b) in a.iter_mut().zip(b) { *a = V4 { x: a.x + b.x * k, y: a.y + b.y * k, z: a.z + b.z * k, w: a.w + b.w * k }; }
}
#[inline(never)]
fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut o = [0.0; 16];
    for i in 0..4 { for j in 0..4 { for k in 0..4 { o[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j]; } } }
    o
}

fn main() {
    let s = Suite::new();
    let mut r = Rng(0xA0761D6478BD642F);
    const N: usize = 4096;
    let i32s: Vec<i32> = (0..N).map(|_| r.next() as i32 >> 8).collect();
    let j32s: Vec<i32> = (0..N).map(|_| r.next() as i32 >> 8).collect();
    let mut d32 = vec![0i32; N];
    let mut u32s = vec![0u32; N];
    let i16s: Vec<i16> = (0..N).map(|_| r.next() as i16 >> 4).collect();
    let j16s: Vec<i16> = (0..N).map(|_| r.next() as i16 >> 4).collect();
    let u64s: Vec<u64> = (0..N).map(|_| r.next()).collect();
    let i64s: Vec<i64> = (0..N).map(|_| r.next() as i64 >> 2).collect();
    let bytes: Vec<u8> = (0..4 * N).map(|_| r.next() as u8).collect();
    let mut b2: Vec<u8> = (0..4 * N).map(|_| r.next() as u8).collect();
    let letters: Vec<u8> = (0..N).map(|_| b"abcXYZ0189"[r.next() as usize % 10]).collect();
    let f32s: Vec<f32> = (0..N).map(|_| (r.next() % 1000) as f32 / 999.0).collect();
    let mut g32 = f32s.clone();
    let f64s: Vec<f64> = (0..N).map(|_| (r.next() % 1000) as f64 / 99.0).collect();
    let mut o64 = vec![0f64; N];
    let vs: Vec<V4> = f32s.chunks_exact(4).map(|c| V4 { x: c[0], y: c[1], z: c[2], w: c[3] }).collect();
    let mut ws = vs.clone();
    let m: [f32; 16] = std::array::from_fn(|i| i as f32 * 0.5 - 3.0);
    let sum32 = |a: &[f32]| a.iter().step_by(97).fold(0u64, |h, x| h.rotate_left(7) ^ x.to_bits() as u64);
    let bits = |a: &[V4]| a.iter().step_by(37).fold(0u64, |h, v| (h.rotate_left(9) ^ v.x.to_bits() as u64 ^ (v.w.to_bits() as u64) << 20).wrapping_add((v.y + v.z).to_bits() as u64));

    s.run("fill_i32", || { fill_i32(&mut d32, bb(7)); d32[99] as u64 });
    s.run("iota", || { iota(&mut u32s); u32s[100] as u64 });
    s.run("add_slices", || { add_slices(&mut d32, bb(&i32s), bb(&j32s)); d32[5] as u64 });
    s.run("xor_bytes", || { b2.copy_from_slice(&bytes[..]); xor_bytes(&mut b2, bb(&bytes[1..])); b2[77] as u64 });
    s.run("sum_bytes", || sum_bytes(bb(&bytes)));
    s.run("dot_i16", || dot_i16(bb(&i16s), bb(&j16s)) as u64);
    s.run("min_max", || { let x = min_max(bb(&i32s)); x.0 as u64 ^ x.1 as u64 });
    s.run("max_u64", || max_u64(bb(&u64s)));
    s.run("sad_u8", || sad_u8(bb(&bytes[..N]), bb(&bytes[N..2 * N])) as u64);
    s.run("gray", || { gray(bb(&bytes), &mut b2[..N]); b2[9] as u64 });
    s.run("blend", || { b2[..N].copy_from_slice(&bytes[..N]); blend(&mut b2[..N], bb(&bytes[N..2 * N]), bb(90)); b2[9] as u64 });
    s.run("to_f32", || { to_f32(bb(&bytes[..N]), &mut g32); sum32(&g32) });
    s.run("to_u8", || { to_u8(bb(&f32s), &mut b2[..N]); b2[50] as u64 });
    s.run("clamp_f32", || { g32.copy_from_slice(&f32s); clamp_f32(&mut g32); sum32(&g32) });
    s.run("hypot2", || { hypot2(bb(&f64s), bb(&f64s[1..]), &mut o64); o64[77].to_bits() });
    s.run("reverse_u32", || { iota(&mut u32s); reverse_u32(bb(&mut u32s)); u32s[3] as u64 });
    s.run("prefix_sum", || { iota(&mut u32s); prefix_sum(bb(&mut u32s)); u32s[N - 1] as u64 });
    s.run("deltas", || { deltas(bb(&i32s), &mut d32); d32[1] as u64 });
    s.run("any_eq", || any_eq(bb(&u32s), bb(0xFFFF_FFF1)) as u64);
    s.run("position", || position(bb(&letters), bb(b'!')).unwrap_or(3) as u64);
    s.run("all_alnum", || all_ascii_alnum(bb(&letters)) as u64);
    s.run("eq_slices", || { let c = u32s.clone(); eq_slices(bb(&u32s), bb(&c)) as u64 });
    s.run("count_range", || count_range(bb(&bytes)) as u64);
    s.run("mul_u64", || mul_u64(bb(&u64s), bb(0x9E37_79B9)));
    s.run("relu_sum", || { g32.copy_from_slice(&f32s); relu_sum(&mut g32, bb(&f32s)); sum32(&g32) });
    s.run("pair_max", || cumulative_max(bb(&i64s)) as u64);
    s.run("short_sums_7", || short_sums(bb(&i32s), bb(7)) as u64);
    s.run("short_sums_20", || short_sums(bb(&i32s), bb(20)) as u64);
    s.run("short_xor_13", || { b2[..N].copy_from_slice(&bytes[..N]); short_xor(&mut b2, bb(13)); b2[7] as u64 });
    s.run("short_xor_37", || { b2[..N].copy_from_slice(&bytes[..N]); short_xor(&mut b2, bb(37)); b2[7] as u64 });
    s.run("quat_mul", || { quat_mul(bb(&vs), bb(&vs), &mut ws); bits(&ws) });
    s.run("vec4_axpy", || { ws.copy_from_slice(&vs); vec4_axpy(&mut ws, bb(&vs), bb(0.25)); bits(&ws) });
    s.run("mat4_mul", || { let mut x = m; for _ in 0..50 { x = mat4_mul(bb(&x), bb(&m)); for v in &mut x { *v *= 0.01; } } x[5].to_bits() as u64 });
}
