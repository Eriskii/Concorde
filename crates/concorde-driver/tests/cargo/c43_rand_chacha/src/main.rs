use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::{ChaCha12Rng, ChaCha20Rng, ChaCha8Rng};

fn main() {
    let mut r = ChaCha8Rng::seed_from_u64(42);
    for _ in 0..5 {
        println!("{}", r.next_u32());
    }
    let mut b = [0u8; 16];
    r.fill_bytes(&mut b);
    println!("{:?}", b);
    let mut r20 = ChaCha20Rng::from_seed([7; 32]);
    println!("{} {}", r20.next_u64(), r20.get_word_pos());
    r20.set_stream(3);
    r20.set_word_pos(100);
    println!("{} {}", r20.next_u32(), r20.get_stream());
    let mut r12 = ChaCha12Rng::seed_from_u64(1);
    let v: Vec<u64> = (0..3).map(|_| r12.next_u64()).collect();
    println!("{:?}", v);
    let a = ChaCha8Rng::seed_from_u64(9);
    let mut c = a.clone();
    println!("{} {}", c.next_u32(), a == ChaCha8Rng::seed_from_u64(9));
}
