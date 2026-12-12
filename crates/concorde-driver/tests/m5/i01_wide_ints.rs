// i128/u128 through the intrinsics: with-overflow pairs, checked/saturating/wrapping arithmetic, shifts and
// rotations, divisions, bit counts and byte swaps, and casts to and from floats (Rust's saturating `as`).
use std::hint::black_box;

fn main() {
    let us: [u128; 6] = [0, 1, u128::MAX, 1 << 127, 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210, 12345678901234567890];
    let is: [i128; 6] = [0, -1, i128::MAX, i128::MIN, -0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210, 98765432109876543210];
    for i in 0..6 {
        let (a, b) = (black_box(us[i]), black_box(us[(i + 2) % 6]));
        let (x, y) = (black_box(is[i]), black_box(is[(i + 1) % 6]));
        println!("u {a:x} {b:x}");
        println!("  add {:?} sub {:?} mul {:?}", a.overflowing_add(b), a.overflowing_sub(b), a.overflowing_mul(b));
        println!("  sat {} {}", a.saturating_add(b), a.saturating_sub(b));
        println!("  checked {:?} {:?} {:?}", a.checked_div(b), a.checked_rem(b), a.checked_mul(b));
        println!("  rot {:x} {:x}", a.rotate_left(i as u32 * 37), a.rotate_right(i as u32 * 53));
        println!("  sh {:x} {:x}", a.wrapping_shl(i as u32 * 29), a.wrapping_shr(i as u32 * 23));
        println!("  bits {} {} {} {:x} {:x}", a.count_ones(), a.leading_zeros(), a.trailing_zeros(), a.swap_bytes(), a.reverse_bits());
        println!("  f {} {} {}", a as f64, a as f32, (a as f64) as u128);
        println!("i {x} {y}");
        println!("  add {:?} sub {:?} mul {:?}", x.overflowing_add(y), x.overflowing_sub(y), x.overflowing_mul(y));
        println!("  sat {} {}", x.saturating_add(y), x.saturating_sub(y));
        println!("  checked {:?} {:?}", x.checked_div(y), x.checked_rem(y));
        println!("  bits {} {} {} {:x}", x.count_ones(), x.leading_zeros(), x.trailing_zeros(), x.swap_bytes());
        println!("  sh {} {}", x.wrapping_shr(i as u32 * 31), x.wrapping_shl(i as u32 * 17));
        println!("  f {} {}", x as f64, x as f32);
    }
    for f in [0.0f64, -1.5, 1e20, -1e38, 1.7e38, 3.5e38, f64::NAN, f64::INFINITY, -f64::INFINITY, 2f64.powi(127)] {
        println!("{f} -> {} {}", f as i128, f as u128);
    }
    for f in [3.4e38f32, -3.4e38, f32::NAN, 1e30, -0.5] {
        println!("{f} -> {} {}", f as i128, f as u128);
    }
}
