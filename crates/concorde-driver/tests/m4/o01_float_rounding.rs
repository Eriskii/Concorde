// Floats round after every operation: `a * b + c` is never fused into one, at any optimization level (only `mul_add`
// is). Volatile accesses and `black_box` keep their values.
use std::hint::black_box as bb;

#[inline(never)]
fn mla(a: f64, b: f64, c: f64) -> f64 {
    a * b + c
}
#[inline(never)]
fn mls(a: f32, b: f32, c: f32) -> f32 {
    c - a * b
}
#[inline(never)]
fn axpy(y: &mut [f32], x: &[f32], k: f32) {
    for (y, x) in y.iter_mut().zip(x) {
        *y = *y * 0.7 + k * *x;
    }
}
#[inline(never)]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn main() {
    println!("{:016x} {:08x}", mla(bb(0.1), bb(3.0), bb(-0.3)).to_bits(), mls(bb(0.1), bb(3.0), bb(0.3)).to_bits());
    println!("{:016x}", bb(0.1f64).mul_add(bb(3.0), bb(-0.3)).to_bits());
    let mut y = [0.1f32, 1.3, 2.7, 3.3, 4.1, 5.9, 6.1, 7.7, 8.3];
    axpy(&mut y, bb(&[1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9]), bb(1.7));
    println!("{:?}", y.map(f32::to_bits));
    let v: Vec<f64> = (0..37).map(|i| i as f64 * 0.1).collect();
    println!("{:016x}", dot(bb(&v), bb(&v)).to_bits());
    let mut cell = (1u8, [2u32; 5], 3.5f64);
    unsafe {
        let p = &raw mut cell;
        p.write_volatile((9, [7; 5], 0.25));
        let r = p.read_volatile();
        println!("{r:?} {:?}", bb(r));
    }
}
