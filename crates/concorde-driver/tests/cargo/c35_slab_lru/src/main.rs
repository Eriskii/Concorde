use lru::LruCache;
use slab::Slab;
use std::num::NonZeroUsize;

fn main() {
    let mut s = Slab::new();
    let a = s.insert("alpha");
    let b = s.insert("beta");
    let c = s.insert("gamma");
    s.remove(b);
    let d = s.insert("delta");
    println!("{a} {b} {c} {d} {} {:?}", s.len(), s.get(b));
    for (k, v) in &s {
        println!("{k}: {v}");
    }
    s.retain(|_, v| v.len() > 4);
    println!("{:?}", s.iter().map(|(k, v)| (k, *v)).collect::<Vec<_>>());

    let mut cache = LruCache::new(NonZeroUsize::new(3).unwrap());
    for (k, v) in [("a", 1), ("b", 2), ("c", 3)] {
        cache.put(k, v);
    }
    println!("{:?}", cache.get(&"a"));
    cache.put("d", 4);
    let gb = cache.get(&"b").copied();
    println!("{:?} {:?} {}", gb, cache.peek(&"c"), cache.len());
    println!("{:?}", cache.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>());
    println!("{:?} {:?}", cache.pop_lru(), cache.push("e", 5));
    cache.resize(NonZeroUsize::new(1).unwrap());
    println!("{:?}", cache.iter().collect::<Vec<_>>());
}
