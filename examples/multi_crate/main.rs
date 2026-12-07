#![allow(unused)]

pub mod ds;
pub mod math;

use ds::search::binary_search;
use math::{gcd, pow_mod};

macro_rules! check_val {
    ($name:expr, $got:expr, $exp:expr) => {
        assert_eq!($got, $exp);
        println!("{} = {}", $name, $got);
    };
}

fn main() {
    let g = gcd(1071, 462);
    check_val!("gcd", g, 21);

    let p = pow_mod(3, 13, 1000000007);
    check_val!("pow_mod", p, 1594323);

    let sorted: [i64; 8] = [2, 5, 9, 14, 21, 33, 47, 88];
    let idx = binary_search(&sorted, 33);
    check_val!("bs_idx", idx, 5);
    let miss = binary_search(&sorted, 15);
    check_val!("bs_miss", miss, -1);
}
