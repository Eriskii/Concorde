// 128-bit arithmetic whose low half's carry is read a few instructions later, at every edge of the type.
use std::hint::black_box as bb;

#[inline(never)]
fn add(a: i128, b: i128) -> i128 {
    a.saturating_add(b)
}
#[inline(never)]
fn sub(a: i128, b: i128) -> i128 {
    a.saturating_sub(b)
}
#[inline(never)]
fn checked(a: i128, b: i128) -> (Option<i128>, Option<i128>, Option<u128>) {
    (a.checked_add(b), a.checked_sub(b), (a as u128).checked_add(b as u128))
}
#[inline(never)]
fn square_and_add(a: u64, b: usize) -> i128 {
    (a as i128).saturating_mul(a as i128).saturating_add(b as i128 + 84)
}
// Constants of 0 and spilled halves between the halves of an operation.
#[inline(never)]
fn many(v: &[u64; 6]) -> [i128; 6] {
    let w = v.map(|x| x as i128);
    let s = [w[0] + w[1], w[1] - w[2], -w[2], w[3] + (w[4] << 64), (w[4] << 64) - w[5], w[5] + w[0]];
    let m = s.map(|x| if x < w[0] { 0 } else { x });
    [m[0] + s[5], m[1] - s[4], m[2] + s[3], m[3] - s[2], m[4] + s[1], m[5] - s[0]]
}

fn main() {
    let edges = [
        0,
        1,
        -1,
        5,
        -7,
        i128::MAX,
        i128::MIN,
        i128::MAX - 3,
        1 << 64,
        -(1 << 64),
        u64::MAX as i128,
        13043817825332782212,
    ];
    for a in edges {
        for b in edges {
            let (a, b) = (bb(a), bb(b));
            println!("{a} {b}: {} {} {:?} {}", add(a, b), sub(a, b), checked(a, b), square_and_add(a as u64, b as usize));
        }
    }
    for k in 0..40u64 {
        let v = [k, u64::MAX - k, k << 60, u64::MAX, k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 2, 1];
        println!("{:?}", many(bb(&v)));
    }
}
