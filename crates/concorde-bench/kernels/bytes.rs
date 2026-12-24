//! Byte and bit work: scanning, hashing, codecs, parsing.
#[path = "harness.rs"]
mod harness;
use harness::{Rng, Suite};
use std::hint::black_box as bb;

#[inline(never)]
fn fnv1a(b: &[u8]) -> u64 { b.iter().fold(0xcbf29ce484222325, |h, &c| (h ^ c as u64).wrapping_mul(0x100000001b3)) }
#[inline(never)]
fn fx_mix(seed: u64, n: u64) -> u64 {
    let mut h = seed;
    for i in 0..n {
        let x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ h;
        let q = (x / 13).wrapping_add(x % 7);
        let b = x.leading_zeros() as u64 | ((x.swap_bytes() & 0xFFFF) << 16);
        h = h.rotate_left(5).wrapping_add(x.rotate_left(17) ^ (x >> 23) ^ q ^ b).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    h
}
#[inline(never)]
fn crc32(t: &[u32; 256], b: &[u8]) -> u32 { !b.iter().fold(!0u32, |c, &x| t[((c ^ x as u32) & 255) as usize] ^ (c >> 8)) }
const K: [u32; 64] = {
    // Not SHA-256's constants: any fixed odd mix keeps the round structure.
    let mut k = [0u32; 64];
    let mut i = 0;
    let mut x = 0x428a2f98u32;
    while i < 64 { k[i] = x; x = x.wrapping_mul(0x01000193).rotate_left(9) ^ 0x71374491; i += 1; }
    k
};
#[inline(never)]
fn sha_like(data: &[u8]) -> u32 {
    let mut s = [0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    for blk in data.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (w, c) in w.iter_mut().zip(blk.chunks_exact(4)) { *w = u32::from_be_bytes(c.try_into().unwrap()); }
        for i in 16..64 {
            let a = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let b = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(a).wrapping_add(w[i - 7]).wrapping_add(b);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = s;
        for i in 0..64 {
            let t1 = h.wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25)).wrapping_add((e & f) ^ (!e & g)).wrapping_add(K[i]).wrapping_add(w[i]);
            let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22)).wrapping_add((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d.wrapping_add(t1); d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (s, v) in s.iter_mut().zip([a, b, c, d, e, f, g, h]) { *s = s.wrapping_add(v); }
    }
    s.iter().fold(0, |x, y| x ^ y)
}
#[inline(never)]
fn hex(b: &[u8], out: &mut Vec<u8>) { out.clear(); for &x in b { out.push(b"0123456789abcdef"[(x >> 4) as usize]); out.push(b"0123456789abcdef"[(x & 15) as usize]); } }
#[inline(never)]
fn base64(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(b.len() * 4 / 3 + 4);
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 { s.push(if i <= c.len() { T[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' }); }
    }
    s
}
#[inline(never)]
fn count_newlines(b: &[u8]) -> usize { b.iter().filter(|&&c| c == b'\n').count() }
#[inline(never)]
fn upper(b: &mut [u8]) { for c in b { if c.is_ascii_lowercase() { *c -= 32; } } }
#[inline(never)]
fn tokenize(b: &[u8]) -> (usize, usize, usize, u64) {
    let (mut id, mut num, mut punct, mut sum, mut i) = (0, 0, 0, 0u64, 0);
    while i < b.len() {
        match b[i] {
            b' ' | b'\n' | b'\t' => i += 1,
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => { while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; } id += 1; }
            b'0'..=b'9' => { let mut v = 0u64; while i < b.len() && b[i].is_ascii_digit() { v = v.wrapping_mul(10).wrapping_add((b[i] - b'0') as u64); i += 1; } sum = sum.wrapping_add(v); num += 1; }
            _ => { punct += 1; i += 1; }
        }
    }
    (id, num, punct, sum)
}
#[inline(never)]
fn leb128(b: &mut Vec<u8>, xs: &[u64]) -> u64 {
    b.clear();
    for &x in xs { let mut x = x; loop { let c = (x & 127) as u8; x >>= 7; if x == 0 { b.push(c); break; } b.push(c | 128); } }
    let (mut i, mut h) = (0, 0u64);
    while i < b.len() { let (mut v, mut s) = (0u64, 0); loop { let c = b[i]; i += 1; v |= ((c & 127) as u64) << s; if c < 128 { break; } s += 7; } h = h.rotate_left(3) ^ v; }
    h
}
#[inline(never)]
fn popcnt(a: &[u64]) -> u32 { a.iter().map(|x| x.count_ones()).sum() }
#[inline(never)]
fn queens(n: u32, row: u32, c: u32, l: u32, r: u32) -> u64 {
    if row == n { return 1; }
    let mut free = !(c | l | r) & ((1 << n) - 1);
    let mut t = 0;
    while free != 0 { let b = free & free.wrapping_neg(); free ^= b; t += queens(n, row + 1, c | b, (l | b) << 1, (r | b) >> 1); }
    t
}

fn main() {
    let s = Suite::new();
    let mut r = Rng(0xD1B54A32D192ED03);
    let raw: Vec<u8> = (0..16384).map(|_| r.next() as u8).collect();
    let mut src = String::new();
    while src.len() < 32768 { let x = r.next(); src += &match x % 5 { 0 => format!("let v_{} = ", x % 97), 1 => format!("{} ", x % 100_000), 2 => "foo(bar, baz);\n".into(), 3 => "if x < y { z += 1 }\n".into(), _ => format!("ident{} ", x % 13) }; }
    let mut t = [0u32; 256];
    for i in 0..256u32 { let mut c = i; for _ in 0..8 { c = if c & 1 == 1 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 }; } t[i as usize] = c; }
    let xs: Vec<u64> = (0..4096).map(|_| { let x = r.next(); x >> (x % 60) }).collect();
    s.run("fnv1a", || fnv1a(bb(&raw)));
    s.run("fx_mix", || fx_mix(bb(0xFEED_FACE), bb(10_000)));
    s.run("crc32_table", || crc32(bb(&t), bb(&raw)) as u64);
    s.run("sha_rounds", || sha_like(bb(&raw)) as u64);
    let mut o = Vec::new();
    s.run("hex_encode", || { hex(bb(&raw), &mut o); o[1001] as u64 + o.len() as u64 });
    s.run("base64", || { let x = base64(bb(&raw)); x.len() as u64 + x.as_bytes()[77] as u64 });
    s.run("count_newlines", || count_newlines(bb(src.as_bytes())) as u64);
    s.run("ascii_upper", || { let mut v = src.as_bytes().to_vec(); upper(&mut v); v[333] as u64 });
    s.run("utf8_validate", || std::str::from_utf8(bb(src.as_bytes())).unwrap().len() as u64);
    s.run("chars_count", || bb(&src).chars().filter(|c| c.is_alphabetic()).count() as u64);
    s.run("tokenize", || { let x = tokenize(bb(src.as_bytes())); x.0 as u64 ^ (x.1 as u64) << 20 ^ (x.2 as u64) << 40 ^ x.3 });
    s.run("leb128", || leb128(&mut o, bb(&xs)));
    s.run("popcount", || popcnt(bb(&xs)) as u64);
    s.run("queens", || queens(bb(8), 0, 0, 0, 0));
    s.run("split_parse", || bb(&src).split_whitespace().filter_map(|w| w.parse::<u32>().ok()).fold(0, |a, x| a ^ x as u64 * 31));
    s.run("str_find", || (0..8).filter_map(|i| bb(&src).find(["zq9", "+= 1 }", "v_96", "ident12 5", "baz);\nif", "nope", "v_1 = v_2", "ident7"][i])).sum::<usize>() as u64);
}
