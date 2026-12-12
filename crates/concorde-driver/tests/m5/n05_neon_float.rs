// NEON floating-point intrinsics: estimates and steps, rounding modes, conversions, pairwise and across-vector
// reductions, fused multiply-add, complex arithmetic, FRINT32/64.
#![feature(stdarch_neon_ftts, stdarch_neon_fcma)]
use core::arch::aarch64::*;
use core::mem::transmute;

fn hq<T>(name: &str, v: T) {
    let b: [u8; 16] = unsafe { core::mem::transmute_copy(&v) };
    println!("{name}: {:032x}", u128::from_le_bytes(b));
}

fn main() {
    let vals = [
        1.5f32, -2.25, 3.0e10, -0.0, 7.5, 0.1, -123.456, 2.5, 1e-40, -3.5, 4.5, f32::INFINITY, -1e9, 0.5, 65504.0,
        -7.25,
    ];
    let dv = [1.5f64, -2.5, 1e300, -0.75, 3.25, -1e-310, 9.5, -4.5];
    unsafe {
        for i in 0..4 {
            let a = vld1q_f32(vals.as_ptr().add(i * 4));
            let b = vld1q_f32(vals.as_ptr().add((i * 4 + 5) % 13));
            let d = vld1q_f64(dv.as_ptr().add(i * 2));
            println!("chunk {i}");
            hq("vrecpeq_f32", vrecpeq_f32(a));
            hq("vrecpsq_f32", vrecpsq_f32(a, b));
            hq("vrsqrteq_f32", vrsqrteq_f32(a));
            hq("vrsqrtsq_f32", vrsqrtsq_f32(a, b));
            hq("vrecpeq_u32", vrecpeq_u32(transmute(a)));
            hq("vrsqrteq_u32", vrsqrteq_u32(transmute(b)));
            hq("vrndnq_f32", vrndnq_f32(a));
            hq("vrndaq_f32", vrndaq_f32(a));
            hq("vrndpq_f32", vrndpq_f32(a));
            hq("vrndmq_f32", vrndmq_f32(a));
            hq("vrndq_f32", vrndq_f32(a));
            hq("vrndxq_f32", vrndxq_f32(a));
            hq("vrndiq_f64", vrndiq_f64(d));
            hq("vcvtaq_s32_f32", vcvtaq_s32_f32(a));
            hq("vcvtnq_u32_f32", vcvtnq_u32_f32(a));
            hq("vcvtmq_s64_f64", vcvtmq_s64_f64(d));
            hq("vcvtpq_u64_f64", vcvtpq_u64_f64(d));
            hq("vcvtq_s32_f32", vcvtq_s32_f32(a));
            hq("vcvt_f64_f32", vcvt_f64_f32(vget_low_f32(a)));
            hq("vcvtx_high_f32_f64", vcvtx_high_f32_f64(vget_low_f32(b), d));
            hq("vmulxq_f32", vmulxq_f32(a, b));
            hq("vmaxnmq_f32", vmaxnmq_f32(a, b));
            hq("vminq_f64", vminq_f64(d, vdupq_n_f64(0.0)));
            hq("vpmaxnmq_f32", vpmaxnmq_f32(a, b));
            hq("vpaddq_f32", vpaddq_f32(a, b));
            hq("vabdq_f32", vabdq_f32(a, b));
            hq("vfmaq_f32", vfmaq_f32(a, b, a));
            hq("vfmsq_laneq_f32::<2>", vfmsq_laneq_f32::<2>(a, b, a));
            hq("vcageq_f32", vcageq_f32(a, b));
            hq("vcaltq_f64", vcaltq_f64(d, vdupq_n_f64(2.0)));
            hq("vcaddq_rot90_f32", vcaddq_rot90_f32(a, b));
            hq("vcmlaq_rot270_f32", vcmlaq_rot270_f32(a, b, a));
            hq("vcmlaq_f64", vcmlaq_f64(d, d, d));
            hq("vrnd32xq_f32", vrnd32xq_f32(a));
            hq("vrnd64zq_f64", vrnd64zq_f64(d));
            hq("vsqrtq_f32", vsqrtq_f32(vabsq_f32(a)));
            hq("vnegq_f64", vnegq_f64(d));
            println!("vaddvq_f32 {:x}", vaddvq_f32(a).to_bits());
            println!("vmaxvq_f32 {:x}", vmaxvq_f32(a).to_bits());
            println!("vminnmvq_f32 {:x}", vminnmvq_f32(a).to_bits());
            println!("vpaddd_f64 {:x}", vpaddd_f64(d).to_bits());
            println!("vrecpxs_f32 {:x}", vrecpxs_f32(vals[i]).to_bits());
            println!("vrsqrtes_f32 {:x}", vrsqrtes_f32(vals[i + 1]).to_bits());
            println!("vcvtas_s32_f32 {}", vcvtas_s32_f32(vals[i]));
            println!("vcvtnd_u64_f64 {}", vcvtnd_u64_f64(dv[i]));
            println!("vmulxd_f64 {:x}", vmulxd_f64(dv[i], dv[i + 1]).to_bits());
            println!("vfmad_lane? {:x}", vfmad_laneq_f64::<1>(dv[i], dv[i + 2], d).to_bits());
        }
    }
}
