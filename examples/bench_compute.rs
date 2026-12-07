#![allow(unused)]

// Compute-heavy native runtime benchmark:
//   1. Recursive fib(36)          (~48M calls — stresses call/ret/frame/register speed)
//   2. 500x Sieve of Eratosthenes (up to 4096 — stresses tight byte-array loops & bounds checks)
//   3. 200x Quicksort of 256 i64s (stresses slice indexing, swaps, recursion, branches)
//   4. 4000x SHA-256 compress     (stresses 64-round bitwise ALU, rotations, u32 arrays)

fn fib(n: i64) -> i64 {
    if n < 2 {
        return n;
    }
    fib(n - 1) + fib(n - 2)
}

fn run_sieve(iters: i64) -> i64 {
    let mut total: i64 = 0;
    let mut t: i64 = 0;
    while t < iters {
        let mut is_prime: [u8; 4097] = [1; 4097];
        is_prime[0] = 0;
        is_prime[1] = 0;
        let mut p: usize = 2;
        while p * p <= 4096 {
            if is_prime[p] != 0 {
                let mut m = p * p;
                while m <= 4096 {
                    is_prime[m] = 0;
                    m += p;
                }
            }
            p += 1;
        }
        let mut c: i64 = 0;
        let mut i: usize = 2;
        while i <= 4096 {
            if is_prime[i] != 0 {
                c += 1;
            }
            i += 1;
        }
        total += c;
        t += 1;
    }
    total
}

fn swap(a: &mut [i64], i: usize, j: usize) {
    let tmp = a[i];
    a[i] = a[j];
    a[j] = tmp;
}

fn partition(a: &mut [i64], lo: usize, hi: usize) -> usize {
    let pivot = a[hi];
    let mut i = lo;
    let mut j = lo;
    while j < hi {
        if a[j] <= pivot {
            swap(a, i, j);
            i += 1;
        }
        j += 1;
    }
    swap(a, i, hi);
    i
}

fn quicksort(a: &mut [i64], lo: usize, hi: usize) {
    if lo < hi {
        let p = partition(a, lo, hi);
        if p > 0 {
            quicksort(a, lo, p - 1);
        }
        quicksort(a, p + 1, hi);
    }
}

fn run_qsort(iters: i64) -> i64 {
    let mut arr: [i64; 256] = [0; 256];
    let mut acc: i64 = 0;
    let mut t: i64 = 0;
    while t < iters {
        let mut seed: i64 = 123456789 + t * 17;
        let mut i: usize = 0;
        while i < 256 {
            seed = (seed * 1103515245 + 12345) & 0x7FFF_FFFF;
            arr[i] = (seed % 10000) - 5000;
            i += 1;
        }
        quicksort(&mut arr, 0, 255);
        acc = (acc + arr[0] + arr[127] + arr[255]) & 0x7FFF_FFFF;
        t += 1;
    }
    acc
}

fn rotr32(x: u32, n: u32) -> u32 {
    let v = (x as i64) & 0xFFFF_FFFF;
    (((v >> (n as i64)) | ((v << ((32 - n) as i64)) & 0xFFFF_FFFF)) & 0xFFFF_FFFF) as u32
}

fn add32(a: u32, b: u32) -> u32 {
    (((a as i64) + (b as i64)) & 0xFFFF_FFFF) as u32
}

fn run_sha256_bench(iters: i64) -> i64 {
    let mut k: [u32; 64] = [0; 64];
    k[0] = 0x428a2f98;
    k[1] = 0x71374491;
    k[2] = 0xb5c0fbcf;
    k[3] = 0xe9b5dba5;
    let mut ki: usize = 4;
    while ki < 64 {
        k[ki] = add32(rotr32(k[ki - 1], 7), k[ki - 4]);
        ki += 1;
    }
    let mut w: [u32; 64] = [0; 64];
    let mut h0: u32 = 0x6a09e667;
    let mut h1: u32 = 0xbb67ae85;
    let mut h2: u32 = 0x3c6ef372;
    let mut h3: u32 = 0xa54ff53a;
    let mut h4: u32 = 0x510e527f;
    let mut h5: u32 = 0x9b05688c;
    let mut h6: u32 = 0x1f83d9ab;
    let mut h7: u32 = 0x5be0cd19;

    let mut t: i64 = 0;
    while t < iters {
        let mut i: usize = 0;
        while i < 16 {
            w[i] = add32(h0, (i as u32) * 0x01010101 + (t as u32));
            i += 1;
        }
        while i < 64 {
            let s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            let s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = add32(add32(w[i - 16], s0), add32(w[i - 7], s1));
            i += 1;
        }
        let mut a = h0;
        let mut b = h1;
        let mut c = h2;
        let mut d = h3;
        let mut e = h4;
        let mut f = h5;
        let mut g = h6;
        let mut h = h7;
        let mut r: usize = 0;
        while r < 64 {
            let s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            let ch = (e & f) ^ (((!e) & 0xFFFF_FFFF) & g);
            let t1 = add32(add32(add32(h, s1), ch), add32(k[r], w[r]));
            let s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = add32(s0, maj);
            h = g;
            g = f;
            f = e;
            e = add32(d, t1);
            d = c;
            c = b;
            b = a;
            a = add32(t1, t2);
            r += 1;
        }
        h0 = add32(h0, a);
        h1 = add32(h1, b);
        h2 = add32(h2, c);
        h3 = add32(h3, d);
        h4 = add32(h4, e);
        h5 = add32(h5, f);
        h6 = add32(h6, g);
        h7 = add32(h7, h);
        t += 1;
    }
    ((h0 ^ h7) as i64) & 0x7FFF_FFFF
}

fn main() {
    let f = fib(35);
    let s = run_sieve(500);
    let q = run_qsort(200);
    let h = run_sha256_bench(2000);
    println!("fib35={} sieve={} qsort={} sha={}", f, s, q, h);
}
