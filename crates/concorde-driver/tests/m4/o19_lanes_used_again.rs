// Straight-line code where a vector needs some of the loaded elements twice and others not at all, in an order that
// another vector of the same elements has not, and one of the elements is also needed alone, afterwards.
use std::hint::black_box;

macro_rules! four {
    ($name:ident, $ty:ty, |$x:ident, $w:ident, $h:ident| $lane:expr) => {
        mod $name {
            /// Each element with the one at half its index; returns element `K`.
            #[inline(never)]
            pub fn halves<const K: usize>(x: &[$ty; 4], w: &[$ty; 4], o: &mut [$ty; 4]) -> $ty {
                let (a, b, c, d) = (x[0], x[1], x[2], x[3]);
                let (p, q, r, s) = (w[0], w[1], w[2], w[3]);
                let lane = |$x: $ty, $w: $ty, $h: $ty| $lane;
                let (e, f, g, h) = (lane(a, p, a), lane(b, q, a), lane(c, r, b), lane(d, s, b));
                o[0] = e;
                o[1] = f;
                o[2] = g;
                o[3] = h;
                [a, b, c, d][K]
            }

            /// The upper half twice, from both arrays; the lower elements are needed for the result only.
            #[inline(never)]
            pub fn upper(x: &[$ty; 4], w: &[$ty; 4], o: &mut [$ty; 4]) -> ($ty, $ty) {
                let (a, b, c, d) = (x[0], x[1], x[2], x[3]);
                let (p, q, r, s) = (w[0], w[1], w[2], w[3]);
                let lane = |$x: $ty, $w: $ty, $h: $ty| $lane;
                let (e, f, g, h) = (lane(a, p, c), lane(b, q, d), lane(c, r, c), lane(d, s, d));
                let lane = |$w: $ty, $x: $ty, $h: $ty| $lane;
                let (e, f, g, h) = (lane(p, e, r), lane(q, f, r), lane(r, g, s), lane(s, h, s));
                o[0] = e;
                o[1] = f;
                o[2] = g;
                o[3] = h;
                (a, q)
            }
        }
    };
}

four!(f32s, f32, |x, w, h| x * w - h);
four!(f32d, f32, |x, w, h| (x + w) * w / h - h);
four!(u32s, u32, |x, w, h| (x ^ w).wrapping_sub(h));
four!(i32s, i32, |x, w, h| ((x & w) ^ (w >> 3)).wrapping_sub(h));

macro_rules! many {
    ($name:ident, $ty:ty, $n:literal, [$($k:literal)*]) => {
        #[inline(never)]
        fn $name<const K: usize>(x: &[$ty; $n], w: &[$ty; $n], o: &mut [$ty; $n]) -> $ty {
            let v = [$((x[$k].wrapping_mul(w[$k]) ^ w[$k]).wrapping_sub(x[$k / 2])),*];
            let last = x[K];
            $(o[$k] = v[$k];)*
            last
        }
    };
}

many!(shorts, u16, 8, [0 1 2 3 4 5 6 7]);
many!(bytes, u8, 16, [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]);

/// The same in a loop; the last element of each group goes on to the next round, where it is subtracted alone.
#[inline(never)]
fn chain(x: &[f32], o: &mut [f32]) -> f32 {
    let mut last = 0.5;
    for (x, o) in x.chunks_exact(4).zip(o.chunks_exact_mut(4)) {
        let (a, b, c, d) = (x[0], x[1], x[2], x[3]);
        let (e, f, g, h) = (a * a - a, b * b - a, c * c - b, d * d - b);
        o[0] = e;
        o[1] = f;
        o[2] = g;
        o[3] = h;
        last = d - last * 0.5;
    }
    last
}

macro_rules! show {
    ($name:ident, $x:expr, $w:expr) => {
        let (x, w) = (black_box($x), black_box($w));
        let mut o = black_box(x);
        println!("{} {o:?}", $name::halves::<0>(&x, &w, &mut o));
        println!("{} {o:?}", $name::halves::<1>(&x, &w, &mut o));
        println!("{} {o:?}", $name::halves::<2>(&x, &w, &mut o));
        println!("{} {o:?}", $name::halves::<3>(&x, &w, &mut o));
        println!("{:?} {o:?}", $name::upper(&x, &w, &mut o));
    };
}

fn main() {
    show!(f32s, [1.5, -2.25, 3.0, 4.75], [0.5, 7.0, -1.25, 2.0]);
    show!(f32d, [1.5, -2.25, 3.0, 4.75], [0.5, 7.0, -1.25, 2.0]);
    show!(u32s, [3, 0x8000_0001, 77, u32::MAX], [9, 1 << 30, 12345, 6]);
    show!(i32s, [3, i32::MIN + 1, 77, -1], [-9, 1 << 30, 12345, 6]);
    let (x, w) = (black_box([3, 5, 700, 11, 13, 1700, 19, 23]), black_box([2, 40_000, 6, 8, 65_535, 12, 14, 16]));
    let mut o = [0; 8];
    println!("{} {o:?}", shorts::<5>(&x, &w, &mut o));
    println!("{} {o:?}", shorts::<7>(&x, &w, &mut o));
    println!("{} {o:?}", shorts::<2>(&x, &w, &mut o));
    let x: [u8; 16] = black_box(std::array::from_fn(|k| (k as u8).wrapping_mul(17).wrapping_add(3)));
    let w: [u8; 16] = black_box(std::array::from_fn(|k| (k as u8).wrapping_mul(29).wrapping_add(200)));
    let mut o = [0; 16];
    println!("{} {o:?}", bytes::<8>(&x, &w, &mut o));
    println!("{} {o:?}", bytes::<13>(&x, &w, &mut o));
    println!("{} {o:?}", bytes::<15>(&x, &w, &mut o));
    let x: Vec<f32> = black_box((0..24).map(|k| (k * 5 % 11) as f32 - 3.5).collect());
    let mut o = vec![0.0; 24];
    println!("{} {o:?}", chain(&x, &mut o));
}
