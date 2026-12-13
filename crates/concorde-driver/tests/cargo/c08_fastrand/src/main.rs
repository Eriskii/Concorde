fn main() {
    let mut rng = fastrand::Rng::with_seed(7);
    let xs: Vec<u32> = (0..8).map(|_| rng.u32(..100)).collect();
    println!("{xs:?}");
    println!("{} {} {}", rng.u64(..), rng.i8(-5..5), rng.bool());
    println!("{:.6} {:.6}", rng.f64(), rng.f32());
    let mut v: Vec<u32> = (1..=10).collect();
    rng.shuffle(&mut v);
    println!("{v:?}");
    let s: String = (0..12).map(|_| rng.alphanumeric()).collect();
    println!("{s}");
    println!("{:?}", rng.choice([1, 2, 3, 4, 5]));
    let mut bytes = [0u8; 6];
    rng.fill(&mut bytes);
    println!("{bytes:?}");
    let mut f = rng.fork();
    println!("{} {}", f.usize(..1000), rng.usize(..1000));
}
