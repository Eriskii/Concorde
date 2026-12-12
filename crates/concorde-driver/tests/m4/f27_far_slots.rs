// A function with more slots than the scaled offsets reach (4 KiB of bytes and overflow flags, 32 KiB of words):
// the retry reserves a pool and a scratch area, and every access beyond reach goes through the scratch area
// (`concorde-codegen` `far.rs`), call arguments and results included. (One macro call per step: a single
// expansion of all 480 steps loses the ones after about 300, a front issue of its own.)
use std::hint::black_box;

fn id<T>(x: T) -> T {
    black_box(x)
}

fn big() -> (u64, u64, u8, u32) {
    let (mut s, mut x, mut b, mut w) = (0u64, 0u64, 0u8, 0u32);
    macro_rules! st {
        () => {
            s = s.wrapping_add(id(x) + 1);
            b = b ^ (id(x as u8) < 7) as u8;
            w = w + id(x as u16) as u32 * 3;
            x = id(x) + 1;
        };
    }
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!(); st!();
    (s, x, b, w)
}

fn main() {
    println!("{:?}", big());
    let v: Vec<u128> = (0..40).map(|i| id(i as u128) << 70).collect();
    println!("{}", v.iter().sum::<u128>());
}
