use indexmap::{IndexMap, IndexSet};

fn main() {
    let mut m: IndexMap<&str, i32> = IndexMap::new();
    for (i, w) in ["zeta", "alpha", "mid", "alpha", "beta", "zeta"].iter().enumerate() {
        *m.entry(w).or_insert(0) += i as i32;
    }
    println!("{m:?}");
    println!("{:?} {:?}", m.get_index(1), m.get_index_of("beta"));
    m.swap_remove("alpha");
    println!("{m:?}");
    m.shift_remove("zeta");
    m.insert("new", 100);
    m.sort_keys();
    println!("{m:?} first={:?} last={:?}", m.first(), m.last());
    let s: IndexSet<char> = "mississippi".chars().collect();
    println!("{s:?} {}", s.len());
    let other: IndexSet<char> = "pis".chars().collect();
    println!("{:?}", s.difference(&other).collect::<Vec<_>>());
    let mut big: IndexMap<u32, String> = (0..1000).map(|i| (i * 37 % 1000, i.to_string())).collect();
    big.retain(|k, _| k % 100 == 0);
    println!("{:?}", big.keys().collect::<Vec<_>>());
}
