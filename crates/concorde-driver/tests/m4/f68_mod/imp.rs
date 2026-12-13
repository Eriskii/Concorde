// `extern crate test;` in a module file: the program links libtest (only the root file was searched for it).
extern crate test;

use self::test::black_box;

macro_rules! check {
    ($v:expr, $src:ident -> $dst:ident) => {{
        const X: $src = $v;
        const Y: $dst = X as $dst;
        println!("{} {} as {}: const {} run-time {}", stringify!($v), stringify!($src), stringify!($dst), Y,
            black_box::<$src>($v) as $dst);
    }};
}

pub fn run() {
    check!(f32::INFINITY, f32 -> i8);
    check!(f32::NEG_INFINITY, f32 -> i8);
    check!(f32::NAN, f32 -> i16);
    check!(f64::INFINITY, f64 -> i64);
    check!(f64::NEG_INFINITY, f64 -> i64);
    check!(1e19, f64 -> i64);
    check!(1e19, f64 -> u64);
    check!(-1.5, f64 -> u32);
    check!(3e9, f32 -> i32);
    check!(4e9, f32 -> u32);
    check!(1e40, f64 -> u128);
    check!(-1e40, f64 -> i128);
    check!(255.9, f64 -> u8);
    check!(-128.9, f32 -> i8);
}
