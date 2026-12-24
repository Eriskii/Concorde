//! Scalar loops, bounds checks and control flow, as they are commonly written.
#[path = "harness.rs"]
mod harness;
use harness::{Rng, Suite};
use std::hint::black_box as bb;

#[inline(never)]
fn histogram(b: &[u8]) -> [u32; 256] { let mut h = [0; 256]; for &x in b { h[x as usize] += 1; } h }
#[inline(never)]
fn grid_flood(g: &mut [u8], w: usize, h: usize) -> u32 {
    let mut n = 0;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            if g[y * w + x] == 1 && (g[(y - 1) * w + x] == 2 || g[y * w + x - 1] == 2 || g[y * w + x + 1] == 2 || g[(y + 1) * w + x] == 2) {
                g[y * w + x] = 2;
                n += 1;
            }
        }
    }
    n
}
#[inline(never)]
fn life(a: &[Vec<u8>], b: &mut [Vec<u8>]) -> u32 {
    let (h, w) = (a.len(), a[0].len());
    let mut alive = 0;
    for y in 0..h {
        for x in 0..w {
            let mut n = 0;
            for dy in [h - 1, 0, 1] {
                for dx in [w - 1, 0, 1] {
                    if dy != 0 || dx != 0 { n += a[(y + dy) % h][(x + dx) % w]; }
                }
            }
            b[y][x] = matches!((a[y][x], n), (1, 2) | (_, 3)) as u8;
            alive += b[y][x] as u32;
        }
    }
    alive
}
#[inline(never)]
fn insertion_sort(v: &mut [i32]) {
    for i in 1..v.len() {
        let mut j = i;
        while j > 0 && v[j - 1] > v[j] { v.swap(j - 1, j); j -= 1; }
    }
}
#[inline(never)]
fn binary_search(v: &[u32], keys: &[u32]) -> usize {
    let mut found = 0;
    for &k in keys {
        let (mut lo, mut hi) = (0, v.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if v[mid] < k { lo = mid + 1 } else { hi = mid }
        }
        found += (lo < v.len() && v[lo] == k) as usize;
    }
    found
}
#[inline(never)]
fn knapsack(ws: &[usize], vs: &[u32], cap: usize) -> u32 {
    let mut best = vec![0u32; cap + 1];
    for i in 0..ws.len() {
        for c in (ws[i]..=cap).rev() { best[c] = best[c].max(best[c - ws[i]] + vs[i]); }
    }
    best[cap]
}
#[inline(never)]
fn edit_distance(a: &[u8], b: &[u8]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diag = i;
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let next = (diag + (x != y) as usize).min(row[j] + 1).min(row[j + 1] + 1);
            diag = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()]
}
#[inline(never)]
fn floyd(d: &mut Vec<Vec<u32>>) {
    let n = d.len();
    for k in 0..n { for i in 0..n { for j in 0..n { d[i][j] = d[i][j].min(d[i][k] + d[k][j]); } } }
}
#[inline(never)]
fn adler32(b: &[u8]) -> u32 {
    let (mut s, mut t) = (1u32, 0u32);
    for c in b.chunks(5552) {
        for &x in c { s += x as u32; t += s; }
        (s, t) = (s % 65521, t % 65521);
    }
    t << 16 | s
}
#[inline(never)]
fn sha256(state: &mut [u32; 8], block: &[u8; 64]) {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut w = [0u32; 64];
    for (i, c) in block.chunks_exact(4).enumerate() { w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]); }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let mut v = *state;
    for i in 0..64 {
        let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
        let t1 = v[7].wrapping_add(s1).wrapping_add((v[4] & v[5]) ^ (!v[4] & v[6])).wrapping_add(K[i]).wrapping_add(w[i]);
        let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
        let t2 = s0.wrapping_add((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
        v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
    }
    for (s, x) in state.iter_mut().zip(v) { *s = s.wrapping_add(x); }
}
#[inline(never)]
fn chacha_block(key: &[u32; 16]) -> [u32; 16] {
    fn quarter(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        s[a] = s[a].wrapping_add(s[b]);
        s[d] = (s[d] ^ s[a]).rotate_left(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_left(12);
        s[a] = s[a].wrapping_add(s[b]);
        s[d] = (s[d] ^ s[a]).rotate_left(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_left(7);
    }
    let mut s = *key;
    for _ in 0..10 {
        for i in 0..4 { quarter(&mut s, i, i + 4, i + 8, i + 12); }
        for i in 0..4 { quarter(&mut s, i, (i + 1) % 4 + 4, (i + 2) % 4 + 8, (i + 3) % 4 + 12); }
    }
    for i in 0..16 { s[i] = s[i].wrapping_add(key[i]); }
    s
}
#[inline(never)]
fn siphash(b: &[u8], k: (u64, u64)) -> u64 {
    let mut v = [k.0 ^ 0x736f6d6570736575, k.1 ^ 0x646f72616e646f6d, k.0 ^ 0x6c7967656e657261, k.1 ^ 0x7465646279746573];
    let round = |v: &mut [u64; 4]| {
        v[0] = v[0].wrapping_add(v[1]); v[2] = v[2].wrapping_add(v[3]);
        v[1] = v[1].rotate_left(13) ^ v[0]; v[3] = v[3].rotate_left(16) ^ v[2];
        v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[1]); v[0] = v[0].wrapping_add(v[3]);
        v[1] = v[1].rotate_left(17) ^ v[2]; v[3] = v[3].rotate_left(21) ^ v[0];
        v[2] = v[2].rotate_left(32);
    };
    let mut it = b.chunks_exact(8);
    for c in it.by_ref() {
        let m = u64::from_le_bytes(c.try_into().unwrap());
        v[3] ^= m; round(&mut v); round(&mut v); v[0] ^= m;
    }
    let mut m = (b.len() as u64) << 56;
    for (i, &x) in it.remainder().iter().enumerate() { m |= (x as u64) << (8 * i); }
    v[3] ^= m; round(&mut v); round(&mut v); v[0] ^= m; v[2] ^= 0xff;
    for _ in 0..4 { round(&mut v); }
    v[0] ^ v[1] ^ v[2] ^ v[3]
}
#[inline(never)]
fn atoi_sum(s: &[u8]) -> i64 {
    let (mut sum, mut i) = (0, 0);
    while i < s.len() {
        while i < s.len() && !(s[i].is_ascii_digit() || s[i] == b'-') { i += 1; }
        let neg = i < s.len() && s[i] == b'-';
        if neg { i += 1; }
        let mut v = 0i64;
        while i < s.len() && s[i].is_ascii_digit() { v = v * 10 + (s[i] - b'0') as i64; i += 1; }
        sum += if neg { -v } else { v };
    }
    sum
}
#[inline(never)]
fn itoa(mut n: u64, buf: &mut [u8; 20]) -> usize {
    let mut i = 20;
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 { return 20 - i; }
    }
}
#[inline(never)]
fn gcd_sum(v: &[u32]) -> u32 {
    v.windows(2).map(|p| { let (mut a, mut b) = (p[0], p[1]); while b != 0 { (a, b) = (b, a % b); } a }).fold(0, u32::wrapping_add)
}
#[inline(never)]
fn collatz(n: u32) -> u32 { (1..n).map(|i| { let (mut x, mut k) = (i as u64, 0); while x != 1 { x = if x % 2 == 0 { x / 2 } else { 3 * x + 1 }; k += 1; } k }).max().unwrap() }
#[inline(never)]
fn xorshift_fill(v: &mut [u64], mut x: u64) -> u64 { for e in v { x ^= x << 13; x ^= x >> 7; x ^= x << 17; *e = x; } x }
#[inline(never)]
fn transpose(a: &[f64], b: &mut [f64], n: usize) { for i in 0..n { for j in 0..n { b[j * n + i] = a[i * n + j]; } } }
#[inline(never)]
fn mat4_vec(m: &[[f64; 4]; 4], vs: &[[f64; 4]], out: &mut [[f64; 4]]) {
    for (v, o) in vs.iter().zip(out) { for i in 0..4 { o[i] = 0.0; for j in 0..4 { o[i] += m[i][j] * v[j]; } } }
}
#[inline(never)]
fn csv_fields(s: &[u8]) -> (usize, usize) {
    #[derive(Clone, Copy, PartialEq)]
    enum S { Start, Plain, Quoted, Quote }
    let (mut st, mut fields, mut bytes) = (S::Start, 0, 0);
    for &c in s {
        st = match (st, c) {
            (S::Start | S::Plain | S::Quote, b',' | b'\n') => { fields += 1; S::Start }
            (S::Start, b'"') => S::Quoted,
            (S::Quoted, b'"') => S::Quote,
            (S::Quote, b'"') => { bytes += 1; S::Quoted }
            (S::Quoted, _) => { bytes += 1; S::Quoted }
            (_, _) => { bytes += 1; S::Plain }
        };
    }
    (fields, bytes)
}
#[inline(never)]
fn brainfuck(code: &[u8], tape: &mut [u8; 256]) -> u32 {
    let (mut pc, mut p, mut steps) = (0usize, 0u8, 0);
    while pc < code.len() {
        steps += 1;
        match code[pc] {
            b'>' => p = p.wrapping_add(1),
            b'<' => p = p.wrapping_sub(1),
            b'+' => tape[p as usize] = tape[p as usize].wrapping_add(1),
            b'-' => tape[p as usize] = tape[p as usize].wrapping_sub(1),
            b'[' if tape[p as usize] == 0 => { let mut d = 1; while d > 0 { pc += 1; match code[pc] { b'[' => d += 1, b']' => d -= 1, _ => {} } } }
            b']' if tape[p as usize] != 0 => { let mut d = 1; while d > 0 { pc -= 1; match code[pc] { b'[' => d -= 1, b']' => d += 1, _ => {} } } }
            _ => {}
        }
        pc += 1;
    }
    steps
}
#[inline(never)]
fn two_sum(v: &[i32], target: i32) -> Option<(usize, usize)> {
    for i in 0..v.len() { for j in i + 1..v.len() { if v[i] + v[j] == target { return Some((i, j)); } } }
    None
}
#[inline(never)]
fn rle(b: &[u8], out: &mut [(u8, u32)]) -> usize {
    let (mut n, mut i) = (0, 0);
    while i < b.len() {
        let mut j = i + 1;
        while j < b.len() && b[j] == b[i] { j += 1; }
        out[n] = (b[i], (j - i) as u32);
        (n, i) = (n + 1, j);
    }
    n
}
#[inline(never)]
fn opt_chain(v: &[Option<u32>]) -> u32 {
    let mut s = 0u32;
    for i in 0..v.len() {
        let x = v[i].filter(|x| x % 2 == 0).map(|x| x / 2);
        let y = v.get(i + 1).copied().flatten();
        s = s.wrapping_add(match (x, y) { (Some(a), Some(b)) => a ^ b, (Some(a), None) => a, (None, Some(b)) => b, _ => 7 });
    }
    s
}
#[inline(never)]
fn lower_triangle(a: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n { let mut s = b[i]; for j in 0..i { s -= a[i * n + j] * b[j]; } b[i] = s / a[i * n + i]; }
}
#[inline(never)]
fn heapify(v: &mut [u32]) {
    for start in (0..v.len() / 2).rev() {
        let mut i = start;
        loop {
            let mut c = 2 * i + 1;
            if c >= v.len() { break; }
            if c + 1 < v.len() && v[c + 1] > v[c] { c += 1; }
            if v[i] >= v[c] { break; }
            v.swap(i, c);
            i = c;
        }
    }
}
#[inline(never)]
fn classify(b: &[u8]) -> [u32; 5] {
    let mut n = [0; 5];
    for &c in b {
        let k = match c { b'0'..=b'9' => 0, b'a'..=b'z' | b'A'..=b'Z' | b'_' => 1, b' ' | b'\t' | b'\n' | b'\r' => 2, b'(' | b')' | b'[' | b']' | b'{' | b'}' => 3, _ => 4 };
        n[k] += 1;
    }
    n
}

fn main() {
    let s = Suite::new();
    let mut r = Rng(0x2545F4914F6CDD1D);
    let bytes: Vec<u8> = (0..16384).map(|_| r.next() as u8).collect();
    let text: Vec<u8> = (0..16384).map(|i| if r.next() % 7 == 0 { b" ,\n(\"-"[r.next() as usize % 6] } else { b"a5Zq_091x+"[(r.next() as usize + i) % 10] }).collect();
    let u32s: Vec<u32> = (0..4096).map(|_| r.next() as u32 >> 8).collect();
    let i32s: Vec<i32> = (0..400).map(|_| r.next() as i32 >> 12).collect();
    let mut sorted = u32s.clone();
    sorted.sort();
    let keys: Vec<u32> = (0..512).map(|i| if i % 2 == 0 { sorted[r.next() as usize % 4096] } else { r.next() as u32 >> 8 }).collect();
    s.run("histogram", || histogram(bb(&bytes)).iter().fold(0, |a, &x| a.rotate_left(5) ^ x as u64));
    let grid: Vec<u8> = (0..96 * 64).map(|_| [0, 1, 1, 1, 1, 2][r.next() as usize % 6]).collect();
    s.run("grid_flood", || grid_flood(&mut bb(grid.clone()), bb(96), bb(64)) as u64);
    let cells: Vec<Vec<u8>> = (0..48).map(|_| (0..64).map(|_| (r.next() % 3 == 0) as u8).collect()).collect();
    let mut next = cells.clone();
    s.run("life", || life(bb(&cells), &mut next) as u64);
    s.run("insertion_sort", || { let mut v = i32s.clone(); insertion_sort(&mut v); v[7] as u64 });
    s.run("binary_search", || binary_search(bb(&sorted), bb(&keys)) as u64);
    let ws: Vec<usize> = (0..40).map(|_| r.next() as usize % 60 + 1).collect();
    s.run("knapsack", || knapsack(bb(&ws), bb(&u32s[..40]), bb(500)) as u64);
    s.run("edit_distance", || edit_distance(bb(&text[..200]), bb(&text[300..460])) as u64);
    let dist: Vec<Vec<u32>> = (0..40).map(|_| (0..40).map(|_| r.next() as u32 % 1000 + 1).collect()).collect();
    s.run("floyd", || { let mut d = dist.clone(); floyd(&mut d); d[3][17] as u64 });
    s.run("adler32", || adler32(bb(&bytes)) as u64);
    s.run("sha256", || { let mut st = [1, 2, 3, 4, 5, 6, 7, 8]; for c in bb(&bytes[..1024]).chunks_exact(64) { sha256(&mut st, c.try_into().unwrap()); } st[0] as u64 });
    let key: [u32; 16] = std::array::from_fn(|_| r.next() as u32);
    s.run("chacha_block", || chacha_block(bb(&key))[5] as u64);
    s.run("siphash", || siphash(bb(&bytes[..1021]), bb((3, 4))));
    s.run("atoi_sum", || atoi_sum(bb(&text)) as u64);
    s.run("itoa", || { let mut b = [0; 20]; u32s[..256].iter().map(|&x| itoa(x as u64 * 7919, &mut b)).sum::<usize>() as u64 + b[19] as u64 });
    s.run("gcd_sum", || gcd_sum(bb(&u32s[..512])) as u64);
    s.run("collatz", || collatz(bb(1000)) as u64);
    let mut fill = vec![0u64; 1024];
    s.run("xorshift_fill", || xorshift_fill(bb(&mut fill), bb(88172645463325252)));
    let m64: Vec<f64> = (0..64 * 64).map(|_| (r.next() % 1000) as f64 + 1.0).collect();
    let mut t64 = vec![0.0; 64 * 64];
    s.run("transpose", || { transpose(bb(&m64), &mut t64, bb(64)); t64[77].to_bits() });
    let m4: [[f64; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|j| m64[i * 4 + j]));
    let v4: Vec<[f64; 4]> = (0..256).map(|i| std::array::from_fn(|j| m64[i * 4 + j])).collect();
    let mut o4 = vec![[0.0; 4]; 256];
    s.run("mat4_vec", || { mat4_vec(bb(&m4), bb(&v4), &mut o4); o4[9][2].to_bits() });
    s.run("csv_fields", || { let x = csv_fields(bb(&text)); (x.0 << 32 | x.1) as u64 });
    s.run("brainfuck", || { let mut t = [0; 256]; brainfuck(bb(b"++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.+++++++..+++."), &mut t) as u64 + t[3] as u64 });
    s.run("two_sum", || two_sum(bb(&i32s), bb(i32::MAX)).map_or(1, |x| x.0 as u64));
    let mut runs = vec![(0u8, 0u32); 16384];
    let few: Vec<u8> = (0..16384).scan(0u8, |x, _| { if r.next() % 5 == 0 { *x = r.next() as u8; } Some(*x) }).collect();
    s.run("rle", || rle(bb(&few), &mut runs) as u64);
    let opts: Vec<Option<u32>> = u32s.iter().map(|&x| (x % 3 != 0).then_some(x)).collect();
    s.run("opt_chain", || opt_chain(bb(&opts)) as u64);
    let mut rhs = m64[..64].to_vec();
    s.run("lower_triangle", || { rhs.copy_from_slice(&m64[64..128]); lower_triangle(bb(&m64), 64, &mut rhs); rhs[63].to_bits() });
    s.run("heapify", || { let mut v = u32s.clone(); heapify(&mut v); v[0] as u64 ^ v[99] as u64 });
    s.run("classify", || classify(bb(&text)).iter().fold(0, |a, &x| a.rotate_left(5) ^ x as u64));
}
