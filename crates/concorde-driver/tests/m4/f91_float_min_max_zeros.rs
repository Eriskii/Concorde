// `f64::max` / `f64::min` (and `f32`'s) are LLVM's `maxnum` / `minnum` in rustc's builds, AArch64's `fmaxnm` /
// `fminnm`: a NaN operand yields the other, and of two zeros `max` is `+0.0`, `min` is `-0.0`, in either order. Core's
// fallback body returns the second of two equal operands: `0.0f64.max(-0.0)` was `-0.0`. Found by the fuzzer
// (`tools/fuzz`, seed 57).
use std::hint::black_box as bb;

fn show(x: f64) -> String {
    format!("{:?} {}", x, x.is_sign_negative())
}

fn main() {
    let (p, n) = (bb(0.0f64), bb(-0.0f64));
    println!("{} {}", show(p.max(n)), show(n.max(p)));
    println!("{} {}", show(p.min(n)), show(n.min(p)));
    println!("{} {}", show(n.max(n)), show(p.min(p)));
    println!("{} {}", show(bb(f64::NAN).max(bb(1.5))), show(bb(2.5f64).min(bb(f64::NAN))));
    println!("{} {}", show(bb(3.0f64).max(bb(-7.0))), show(bb(3.0f64).min(bb(-7.0))));
    println!("{} {}", show(bb(f64::INFINITY).min(bb(1e300))), show(bb(f64::NEG_INFINITY).max(bb(-1e300))));
    let (pf, nf) = (bb(0.0f32), bb(-0.0f32));
    println!("{:?} {:?} {:?} {:?}", pf.max(nf), nf.max(pf), pf.min(nf), nf.min(pf));
    println!("{:?} {:?}", bb(f32::NAN).min(bb(-2.0f32)), bb(1.25f32).max(bb(1.25f32)));
    // through the iterator folds
    let v = [bb(-0.0f64), 0.0, -0.0];
    println!("{:?} {:?}", v.iter().copied().fold(f64::NEG_INFINITY, f64::max), v.iter().copied().fold(f64::INFINITY, f64::min));
}
