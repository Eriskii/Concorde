// `as` between every float and integer type: toward zero, clamped to the target's range, NaN to 0.
use std::hint::black_box as bb;

macro_rules! from_float {
    ($f:ty: $($t:ty)*) => { $({
        #[inline(never)]
        fn conv(x: $f) -> $t {
            x as $t
        }
        // The narrow result must be extended correctly as well.
        #[inline(never)]
        fn wide(x: $f) -> i64 {
            (x as $t) as i64
        }
        let two: $f = 2.0;
        let mut v: Vec<$f> = vec![0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 300.0, -300.0, 70000.0, -70000.0];
        v.extend([<$f>::NAN, -<$f>::NAN, <$f>::INFINITY, <$f>::NEG_INFINITY, <$f>::MAX, <$f>::MIN, <$f>::MIN_POSITIVE]);
        // Around the limits of every integer type.
        for e in [7, 8, 15, 16, 31, 32, 63, 64] {
            let p = two.powi(e);
            for d in [-1.0, -0.5, 0.0, 0.5, 1.0] {
                v.extend([p + d, -p + d]);
            }
            let (below, above) = (<$f>::from_bits(p.to_bits() - 1), <$f>::from_bits(p.to_bits() + 1));
            v.extend([below, above, -below, -above]);
        }
        let mut h = 0u64;
        for x in v {
            let (a, b) = (conv(bb(x)), wide(bb(x)));
            assert_eq!(a as i64, b, "{x}");
            h = h.wrapping_mul(31).wrapping_add(b as u64);
        }
        println!("{} -> {}: {h:x}", stringify!($f), stringify!($t));
    })* };
}

macro_rules! from_int {
    ($($t:ty)*) => { $({
        let mut h = 0u64;
        let max = <$t>::MAX;
        for x in [0, 1, 2, 77, max, max - 1, max / 2, max / 2 + 1, max / 3, <$t>::MIN] {
            h = h.wrapping_mul(31).wrapping_add((bb(x) as f64).to_bits());
            h = h.wrapping_mul(31).wrapping_add((bb(x) as f32).to_bits() as u64);
        }
        println!("{} -> f64, f32: {h:x}", stringify!($t));
    })* };
}

fn main() {
    from_float!(f32: u8 i8 u16 i16 u32 i32 u64 i64);
    from_float!(f64: u8 i8 u16 i16 u32 i32 u64 i64);
    from_int!(u8 i8 u16 i16 u32 i32 u64 i64);
}
