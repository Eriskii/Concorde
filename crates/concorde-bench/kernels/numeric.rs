//! Loops over numbers: vectorization, unrolling, strength reduction, bounds checks, FP latency.
#[path = "harness.rs"]
mod harness;
use harness::{Rng, Suite};
use std::hint::black_box as bb;

#[inline(never)]
fn sum_i32(a: &[i32]) -> i64 { a.iter().map(|&x| x as i64).sum() }
#[inline(never)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
#[inline(never)]
fn saxpy(y: &mut [f32], x: &[f32], k: f32) { for (y, x) in y.iter_mut().zip(x) { *y = *y * 0.5 + k * *x; } }
#[inline(never)]
fn max_u8(a: &[u8]) -> u8 { a.iter().copied().max().unwrap_or(0) }
#[inline(never)]
fn count_even(a: &[i32]) -> usize { a.iter().filter(|x| **x & 1 == 0).count() }
#[inline(never)]
fn clamp_abs(a: &[i64]) -> i64 {
    let mut acc = 0i64;
    for &v in a {
        let c = if v < -500 { -500 } else if v > 500 { 500 } else { v };
        acc = acc.wrapping_add(c.abs() ^ (c >> 3));
    }
    acc
}
#[inline(never)]
fn matmul(n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n { s += a[i * n + k] * b[k * n + j]; }
            c[i * n + j] = s;
        }
    }
}
#[inline(never)]
fn matmul_ikj(n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    c.fill(0.0);
    for i in 0..n {
        for k in 0..n {
            let x = a[i * n + k];
            for j in 0..n { c[i * n + j] += x * b[k * n + j]; }
        }
    }
}
#[inline(never)]
fn mandel(w: usize, h: usize) -> u64 {
    let mut tot = 0;
    for py in 0..h {
        for px in 0..w {
            let (cx, cy) = (px as f64 / w as f64 * 3.0 - 2.0, py as f64 / h as f64 * 2.0 - 1.0);
            let (mut x, mut y, mut i) = (0.0, 0.0, 0u64);
            while i < 100 && x * x + y * y <= 4.0 { let t = x * x - y * y + cx; y = 2.0 * x * y + cy; x = t; i += 1; }
            tot += i;
        }
    }
    tot
}
#[derive(Clone, Copy)]
struct Body { p: [f64; 3], v: [f64; 3], m: f64 }
#[inline(never)]
fn nbody(b: &mut [Body; 5], steps: usize) {
    for _ in 0..steps {
        for i in 0..5 {
            for j in i + 1..5 {
                let d = [b[i].p[0] - b[j].p[0], b[i].p[1] - b[j].p[1], b[i].p[2] - b[j].p[2]];
                let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let mag = 0.01 / (d2 * d2.sqrt());
                let (mi, mj) = (b[i].m, b[j].m);
                for k in 0..3 { b[i].v[k] -= d[k] * mj * mag; b[j].v[k] += d[k] * mi * mag; }
            }
        }
        for x in b.iter_mut() { for k in 0..3 { x.p[k] += 0.01 * x.v[k]; } }
    }
}
#[inline(never)]
fn sieve(n: usize) -> usize {
    let mut s = vec![true; n + 1];
    let mut i = 2;
    while i * i <= n { if s[i] { let mut j = i * i; while j <= n { s[j] = false; j += i; } } i += 1; }
    s[2..].iter().filter(|x| **x).count()
}
#[inline(never)]
fn spectral_a(u: &[f64], out: &mut [f64]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = u.iter().enumerate().map(|(j, x)| x / (((i + j) * (i + j + 1) / 2 + i + 1) as f64)).sum();
    }
}
#[inline(never)]
fn stencil(a: &[f32], b: &mut [f32], w: usize, h: usize) {
    for y in 1..h - 1 { for x in 1..w - 1 {
        let i = y * w + x;
        b[i] = 0.2 * (a[i] + a[i - 1] + a[i + 1] + a[i - w] + a[i + w]);
    } }
}
#[inline(never)]
fn lcs(a: &[u8], b: &[u8]) -> u32 {
    let mut prev = vec![0u32; b.len() + 1];
    let mut cur = vec![0u32; b.len() + 1];
    for &x in a {
        for (j, &y) in b.iter().enumerate() { cur[j + 1] = if x == y { prev[j] + 1 } else { prev[j + 1].max(cur[j]) }; }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}
#[inline(never)]
fn modpow_sum(n: u64, m: u64) -> u64 {
    let mut acc = 0;
    for b in 1..n { let (mut r, mut x, mut e) = (1u64, b, 65537u64);
        while e > 0 { if e & 1 == 1 { r = r * x % m; } x = x * x % m; e >>= 1; } acc ^= r; }
    acc
}
#[inline(never)]
fn mul_u128(a: &[u64]) -> u64 { a.windows(2).fold(0u64, |h, w| { let p = w[0] as u128 * w[1] as u128; h.rotate_left(5) ^ (p >> 64) as u64 ^ p as u64 }) }

fn main() {
    let s = Suite::new();
    let mut r = Rng(0x9E3779B97F4A7C15);
    let i32s: Vec<i32> = (0..16384).map(|_| r.next() as i32).collect();
    let i64s: Vec<i64> = (0..16384).map(|_| (r.next() as i32 as i64) % 1024).collect();
    let u8s: Vec<u8> = (0..16384).map(|_| (r.next() % 251) as u8).collect();
    let u64s: Vec<u64> = (0..8192).map(|_| r.next()).collect();
    let fa: Vec<f32> = (0..8192).map(|_| (r.next() % 1000) as f32 / 97.0).collect();
    let fb: Vec<f32> = (0..8192).map(|_| (r.next() % 1000) as f32 / 89.0).collect();
    let da: Vec<f64> = (0..4096).map(|_| (r.next() % 1000) as f64 / 97.0).collect();
    let db: Vec<f64> = (0..4096).map(|_| (r.next() % 1000) as f64 / 89.0).collect();
    s.run("sum_i32", || sum_i32(bb(&i32s)) as u64);
    s.run("dot_f32", || dot_f32(bb(&fa), bb(&fb)).to_bits() as u64);
    s.run("saxpy_f32", || { let mut y = fb.clone(); saxpy(&mut y, bb(&fa), bb(1.5)); y[77].to_bits() as u64 });
    s.run("max_u8", || max_u8(bb(&u8s)) as u64);
    s.run("count_even", || count_even(bb(&i32s)) as u64);
    s.run("clamp_abs", || clamp_abs(bb(&i64s)) as u64);
    let mut c = vec![0.0; 4096];
    s.run("matmul_ijk", || { matmul(bb(64), bb(&da), bb(&db), &mut c); c[1234].to_bits() });
    s.run("matmul_ikj", || { matmul_ikj(bb(64), bb(&da), bb(&db), &mut c); c[1234].to_bits() });
    s.run("mandelbrot", || mandel(bb(96), bb(64)));
    s.run("nbody", || {
        let mut b = [Body { p: [0.0; 3], v: [0.0; 3], m: 39.4 }; 5];
        for (i, x) in b.iter_mut().enumerate() { let f = i as f64; x.p = [f * 4.8, f * -1.1, f * 0.1]; x.v = [f * 0.6, f * 2.8, f * -0.02]; x.m = 39.4 / (f + 1.0); }
        nbody(bb(&mut b), 2000);
        b[0].p[0].to_bits()
    });
    s.run("sieve", || sieve(bb(200_000)) as u64);
    s.run("spectral", || { let mut o = vec![0.0; 256]; spectral_a(bb(&da[..256]), &mut o); o[99].to_bits() });
    let mut out = vec![0f32; 8192];
    s.run("stencil", || { stencil(bb(&fa), &mut out, bb(128), bb(64)); out[1000].to_bits() as u64 });
    s.run("lcs_dp", || lcs(bb(&u8s[..512]), bb(&u8s[512..1024])) as u64);
    s.run("modpow", || modpow_sum(bb(2000), bb(1_000_003)));
    s.run("mul_u128", || mul_u128(bb(&u64s)));
}
