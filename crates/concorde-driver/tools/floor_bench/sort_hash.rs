// Release-build benchmark (docs/FLOOR.md): sorting, deduplication and a HashMap over pseudo-random integers.
use std::collections::HashMap;

fn main() {
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut v: Vec<u64> = Vec::with_capacity(2_000_000);
    for _ in 0..2_000_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.push(x % 1_000_000_007);
    }
    v.sort_unstable();
    v.dedup();
    let mut m: HashMap<u64, u32> = HashMap::new();
    for &k in &v {
        *m.entry(k % 500_000).or_insert(0) += 1;
    }
    let mut sum = 0u64;
    for (k, c) in &m {
        sum = sum.wrapping_add(k.wrapping_mul(*c as u64));
    }
    println!("{} distinct, {} buckets, checksum {}", v.len(), m.len(), sum);
}
