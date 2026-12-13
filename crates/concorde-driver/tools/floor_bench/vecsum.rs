// Release-build benchmark (docs/FLOOR.md): one of std's hot paths alone, against rustc's debug and -O builds.
fn main() {
    let v: Vec<u64> = (0..20_000_000u64).collect();
    let mut s = 0u64;
    for x in v.iter() {
        s = s.wrapping_add(*x);
    }
    let t: u64 = v.iter().map(|x| x * 2).sum();
    println!("{} {}", s, t);
}
