// docs/SIZING.md "hashmap": insert, update, lookup, remove; printed in sorted order (iteration order is random).
use std::collections::HashMap;

fn main() {
    let text = "the quick brown fox jumps over the lazy dog the end";
    let mut counts: HashMap<&str, u32> = HashMap::new();
    for w in text.split(' ') {
        *counts.entry(w).or_insert(0) += 1;
    }
    let mut keys: Vec<_> = counts.keys().copied().collect();
    keys.sort();
    for k in &keys {
        println!("{} {}", k, counts[k]);
    }
    let mut m: HashMap<u64, String> = HashMap::new();
    for i in 0..100u64 {
        m.insert(i * 7 % 101, format!("v{}", i));
    }
    println!("{} {:?} {:?}", m.len(), m.get(&14), m.get(&1000));
    m.remove(&14);
    println!("{} {}", m.len(), m.contains_key(&14));
}
