//! Two groups of tests on one value in one function: the first becomes a lookup in a mask, whose constants go in front of
//! what the value is computed from. The second has to go on asking about the value, not about what stands in its place then.

use std::hint::black_box;

macro_rules! two {
    ($name:ident, $t:ty, $($k:literal)*) => {
        #[inline(never)]
        fn $name(p: $t, q: $t, out: &mut [$t; 8]) -> usize {
            let sums = [$( p.wrapping_add($k) ),*];
            let x = p ^ q;
            out[..sums.len()].copy_from_slice(&sums);
            if x == 8 || x == 20 || x == 23 || x == 45 || x == 60 {
                out[6] = x.wrapping_mul(3);
                if x == 8 || x == 20 || x == 45 {
                    out[5] = 1;
                    return 1;
                }
                out[6] = 7;
                2
            } else if x == 70 || x == 90 || x == 92 || x == 101 || x == 120 {
                out[6] = x.wrapping_mul(5);
                if x == 70 || x == 92 || x == 101 {
                    out[5] = 3;
                    return 3;
                }
                out[6] = 9;
                4
            } else {
                5
            }
        }
    };
}

two!(a1, u64, 1);
two!(a2, u64, 1 2);
two!(a3, u64, 1 2 3);
two!(a4, u64, 1 2 3 4);
two!(b1, u32, 1);
two!(b2, u32, 1 2);
two!(b3, u32, 1 2 3);
two!(b4, u32, 1 2 3 4);

fn main() {
    let (mut o, mut r) = ([0u64; 8], [0u32; 8]);
    for (i, f) in [a1, a2, a3, a4].iter().enumerate() {
        let ways: String = (0..130).map(|x| black_box(f)(0x5555 ^ x, 0x5555, &mut o).to_string()).collect();
        println!("a{} {ways} {:x}", i + 1, o.iter().fold(0, |a: u64, x| a.wrapping_mul(31) ^ x));
    }
    for (i, f) in [b1, b2, b3, b4].iter().enumerate() {
        let ways: String = (0..130).map(|x| black_box(f)(0x5555 ^ x, 0x5555, &mut r).to_string()).collect();
        println!("b{} {ways} {:x}", i + 1, r.iter().fold(0, |a: u32, x| a.wrapping_mul(31) ^ x));
    }
}
