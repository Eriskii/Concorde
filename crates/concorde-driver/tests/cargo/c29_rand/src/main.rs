use rand::distributions::{Alphanumeric, Distribution, Uniform, WeightedIndex};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

fn main() {
    let mut rng = StdRng::seed_from_u64(42);
    let xs: Vec<u32> = (0..5).map(|_| rng.gen_range(0..100)).collect();
    println!("{xs:?}");
    println!("{} {} {:.6}", rng.gen::<u64>(), rng.gen::<bool>(), rng.gen::<f64>());
    let mut v: Vec<i32> = (1..=10).collect();
    v.shuffle(&mut rng);
    println!("{v:?} {:?}", v.choose(&mut rng));
    let die = Uniform::from(1..7);
    let rolls: Vec<u8> = die.sample_iter(&mut rng).take(10).collect();
    println!("{rolls:?}");
    let w = WeightedIndex::new([1, 5, 10]).unwrap();
    let mut counts = [0; 3];
    for _ in 0..1000 {
        counts[w.sample(&mut rng)] += 1;
    }
    println!("{counts:?}");
    let s: String = (&mut rng).sample_iter(&Alphanumeric).take(12).map(char::from).collect();
    println!("{s}");
    let mut buf = [0u8; 8];
    rng.fill(&mut buf);
    println!("{buf:?} {}", rng.gen_ratio(1, 3));
}
