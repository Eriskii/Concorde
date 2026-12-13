use std::hash::{BuildHasher, Hash, Hasher};

fn main() {
    let mut s = siphasher::sip::SipHasher13::new_with_keys(1, 2);
    s.write(b"hello world");
    println!("sip13 {:016x}", s.finish());
    let mut s = siphasher::sip::SipHasher24::new();
    "abc".hash(&mut s);
    println!("sip24 {:016x}", s.finish());
    let s128 = siphasher::sip128::SipHasher::new_with_keys(3, 4);
    let mut s128c = s128;
    use siphasher::sip128::Hasher128;
    s128c.write(b"data");
    println!("sip128 {:032x}", s128c.finish128().as_u128());
    let mut f = fnv::FnvHasher::default();
    f.write(b"fnv me");
    println!("fnv {:016x}", f.finish());
    let mut m: fnv::FnvHashMap<u32, &str> = fnv::FnvHashMap::default();
    m.insert(1, "one");
    m.insert(2, "two");
    let mut v: Vec<_> = m.into_iter().collect();
    v.sort();
    println!("{v:?}");
    let b = foldhash::fast::FixedState::with_seed(42);
    println!("fold {}", b.hash_one("stable") == b.hash_one("stable"));
    let mut fm: foldhash::HashMap<String, usize> = foldhash::HashMap::default();
    for w in "a b a c b a".split(' ') {
        *fm.entry(w.to_string()).or_default() += 1;
    }
    let mut v: Vec<_> = fm.into_iter().collect();
    v.sort();
    println!("{v:?}");
}
