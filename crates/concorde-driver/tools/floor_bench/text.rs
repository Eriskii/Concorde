// Release-build benchmark (docs/FLOOR.md): formatting, splitting, parsing and a BTreeMap of strings.
use std::collections::BTreeMap;
use std::fmt::Write;

fn main() {
    let mut text = String::new();
    for i in 0..300_000u32 {
        let _ = writeln!(text, "key{}={}", i % 5_000, i.wrapping_mul(2_654_435_761) % 100_000);
    }
    let mut m: BTreeMap<String, u64> = BTreeMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            *m.entry(k.to_string()).or_insert(0) += v.parse::<u64>().unwrap();
        }
    }
    let longest = m.keys().map(|k| k.len()).max().unwrap_or(0);
    let total: u64 = m.values().sum();
    let upper: usize = m.keys().filter(|k| k.to_uppercase().ends_with('7')).count();
    println!("{} keys, longest {}, total {}, ending in 7: {}", m.len(), longest, total, upper);
}
