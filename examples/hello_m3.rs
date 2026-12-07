#![allow(unused)]

macro_rules! double_add {
    ($a:expr, $b:expr) => {
        (($a) + ($b)) * 2
    };
}

mod geom {
    pub trait Measurable {
        fn area(&self) -> i64;
        fn twice_area(&self) -> i64 {
            self.area() * 2
        }
    }

    #[derive(Copy, Clone)]
    pub struct Box2D {
        pub w: i64,
        pub h: i64,
    }

    impl Measurable for Box2D {
        fn area(&self) -> i64 {
            self.w * self.h
        }
    }
}

use geom::Box2D;
use geom::Measurable;

enum MyRes {
    Ok(i64),
    Err(i64),
}

fn checked_div(a: i64, b: i64) -> MyRes {
    if b == 0 { MyRes::Err(-1) } else { MyRes::Ok(a / b) }
}

fn sum_slice(s: &[i64]) -> i64 {
    let mut acc = 0;
    for i in 0..s.len() {
        acc += s[i];
    }
    acc
}

fn make_pair(a: i64, b: i64) -> (i64, i64) {
    (a + 1, b * 2)
}

fn main() {
    let b = Box2D { w: 4, h: 5 };
    let twice = b.twice_area(); // 40

    let (p0, p1) = make_pair(10, 7); // (11, 14)
    let m = double_add!(p0, p1); // 50

    let arr: [i64; 4] = [3, 6, 9, 12];
    let sl = sum_slice(&arr[1..4]); // 27

    let scale = 3;
    let f = |v: i64| v * scale;
    let cl = f(4); // 12

    let mut tr = 0;
    if let MyRes::Ok(v) = checked_div(18, 2) {
        tr = v; // 9
    }

    let total = twice + m + sl + cl + tr; // 40+50+27+12+9 = 138
    assert_eq!(total, 138);
    println!("ErisM3 total = {}", total);
}
