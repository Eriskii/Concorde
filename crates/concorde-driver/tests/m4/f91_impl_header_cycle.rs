// An impl header matched against a goal must not bind a variable to a type that holds it through the impl's
// parameters: `&?0: Mul<&?0>` (`&base * &base` with `base` not known yet) against num-rational's
// `impl<'a, T> Mul<T> for &'a Ratio<T>` gave `?0 = Ratio<T>`, `T = &?0`, so `?0 = Ratio<&?0>`; rustc's occurs check
// rejects the impl, and resolving the bindings went on until the check stage passed 10 GB (num-bigint's
// `plain_modpow` in any build with num). Without the impl, `&Big: Mul<&Big>` is the one candidate.
use std::ops::{Mul, Rem};
#[derive(Clone, Debug, Default, PartialEq)]
struct Big(u64);
#[derive(Clone, Debug)]
struct Ratio<T>(T, T);
impl<'a> Mul<&'a Big> for &'a Big {
    type Output = Big;
    fn mul(self, o: &Big) -> Big {
        Big(self.0 * o.0 + 1)
    }
}
impl<'a, T: Clone + Mul<Output = T>> Mul<T> for &'a Ratio<T> {
    type Output = Ratio<T>;
    fn mul(self, o: T) -> Ratio<T> {
        Ratio(self.0.clone() * o, self.1.clone())
    }
}
impl<'a> Rem<&'a Big> for Big {
    type Output = Big;
    fn rem(self, m: &Big) -> Big {
        Big(self.0 % m.0)
    }
}
fn sq(m: &Big, n: u32) -> Big {
    let mut base = Default::default();
    for _ in 0..n {
        base = &base * &base % m;
    }
    base
}
fn main() {
    let r = &Ratio(2u64, 3) * 5;
    println!("{:?} {:?}", r, sq(&Big(7), 3));
}
