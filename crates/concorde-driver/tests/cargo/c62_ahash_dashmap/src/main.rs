use ahash::{AHashMap, AHashSet, RandomState};
use dashmap::DashMap;
use std::hash::BuildHasher;
use std::sync::Arc;

fn main() {
    let mut m: AHashMap<String, usize> = AHashMap::new();
    for w in "the quick brown fox jumps over the lazy dog the end".split(' ') {
        *m.entry(w.to_string()).or_insert(0) += 1;
    }
    let mut v: Vec<_> = m.iter().collect();
    v.sort();
    println!("{:?}", v);
    let s: AHashSet<i32> = (0..10).map(|x| x % 4).collect();
    let mut sv: Vec<_> = s.into_iter().collect();
    sv.sort();
    println!("{:?}", sv);
    let st = RandomState::with_seeds(1, 2, 3, 4);
    println!("{}", st.hash_one("abc") == st.hash_one("abc"));
    let d: Arc<DashMap<u32, u64>> = Arc::new(DashMap::new());
    let hs: Vec<_> = (0..4)
        .map(|t| {
            let d = d.clone();
            std::thread::spawn(move || {
                for i in 0..250u32 {
                    *d.entry(i % 10).or_insert(0) += (t * 1000 + i) as u64;
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    let mut kv: Vec<(u32, u64)> = d.iter().map(|e| (*e.key(), *e.value())).collect();
    kv.sort();
    println!("{:?}", kv);
    println!("{} {:?}", d.len(), d.get(&3).map(|v| *v));
    d.remove(&3);
    d.alter(&4, |_, v| v * 2);
    println!("{} {:?} {:?}", d.len(), d.get(&3).is_none(), d.get(&4).map(|v| *v));
}
