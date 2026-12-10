// docs/SIZING.md "vec + sort": Vec growth, sort, sort_by_key, dedup, binary_search, iterators.
fn main() {
    let mut v: Vec<u32> = Vec::new();
    let mut x: u64 = 12345;
    for _ in 0..200 {
        x = (x * 1103515245 + 12345) % 2147483648;
        v.push((x % 1000) as u32);
    }
    v.sort();
    println!("{} {} {} {}", v.len(), v[0], v[v.len() / 2], v[v.len() - 1]);
    v.dedup();
    println!("dedup {}", v.len());
    let mut w = vec![5, 3, 9, 1, 7];
    w.sort_by(|a, b| b.cmp(a));
    println!("{:?}", w);
    let mut pairs = vec![(3, "c"), (1, "a"), (2, "b")];
    pairs.sort_by_key(|p| p.0);
    println!("{:?}", pairs);
    println!("{:?} {:?}", v.binary_search(&v[3]), w.iter().position(|&e| e == 1));
    let evens: Vec<u32> = v.iter().copied().filter(|e| e % 2 == 0).take(5).collect();
    println!("{:?}", evens);
    let total: u64 = v.iter().map(|&e| e as u64).sum();
    println!("total {}", total);
}
