use bitvec::prelude::*;
use half::{bf16, f16};

fn main() {
    let a = f16::from_f32(1.5);
    let b = f16::from_f64(-0.333);
    println!("{} {} {} {:#06x}", a, b, a * b, b.to_bits());
    println!("{} {} {}", f16::MAX, f16::EPSILON, f16::from_f32(70000.0));
    let c = bf16::from_f32(3.14159);
    println!("{} {:#06x} {}", c, c.to_bits(), c.to_f32());
    let v: Vec<f16> = [0.1f32, 0.2, 0.7].iter().map(|&x| f16::from_f32(x)).collect();
    let s: f32 = v.iter().map(|x| x.to_f32()).sum();
    println!("{:?} {}", v, s);
    let mut bv = bitvec![u8, Msb0; 0; 20];
    bv.set(3, true);
    bv.set(17, true);
    bv[5..9].fill(true);
    println!("{} {} {:?}", bv, bv.count_ones(), bv.iter_ones().collect::<Vec<_>>());
    println!("{:?}", bv.as_raw_slice());
    let data = [0b1010_0101u8, 0xff];
    let bits = data.view_bits::<Lsb0>();
    println!("{} {:?}", bits, bits.first_one());
    let mut acc: BitVec<u32, Lsb0> = BitVec::new();
    for i in 0..40 {
        acc.push(i % 3 == 0);
    }
    println!("{} {}", acc.len(), acc.count_ones());
    let (l, r) = acc.split_at(10);
    println!("{} {}", l, r.len());
}
