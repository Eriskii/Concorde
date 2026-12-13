use hashbrown::{HashMap, HashSet};

fn main() {
    let mut m: HashMap<String, usize> = HashMap::new();
    let text = "a b c a b a d e f a b c";
    for w in text.split(' ') {
        *m.entry(w.to_string()).or_insert(0) += 1;
    }
    let mut counts: Vec<(String, usize)> = m.iter().map(|(k, v)| (k.clone(), *v)).collect();
    counts.sort();
    println!("{counts:?} len={}", m.len());
    m.retain(|_, v| *v > 1);
    let mut keys: Vec<&String> = m.keys().collect();
    keys.sort();
    println!("{keys:?}");
    let a: HashSet<u32> = (0..20).filter(|x| x % 2 == 0).collect();
    let b: HashSet<u32> = (0..20).filter(|x| x % 3 == 0).collect();
    let mut i: Vec<u32> = a.intersection(&b).copied().collect();
    i.sort();
    let mut u: Vec<u32> = a.union(&b).copied().collect();
    u.sort();
    println!("{i:?} {}", u.len());
    let mut big: HashMap<u64, u64> = HashMap::with_capacity(10);
    for k in 0..10_000u64 {
        big.insert(k * 7919 % 100_003, k);
    }
    let s: u64 = big.values().sum();
    println!("{} {} {:?}", big.len(), s, big.get(&(7919 * 3 % 100_003)));
    println!("{:?}", big.remove(&0));
}
