// Release-build benchmark (docs/FLOOR.md): one of std's hot paths alone, against rustc's debug and -O builds.
use std::collections::BTreeMap;
fn main() {
    let mut m: BTreeMap<u64, u64> = BTreeMap::new();
    let mut x = 1u64;
    for _ in 0..300_000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *m.entry(x % 5000).or_insert(0) += x >> 60;
    }
    println!("{}", m.len());
}
