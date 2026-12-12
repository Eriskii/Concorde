// NEON intrinsics whose LLVM intrinsic takes an immediate (const generics): shifts by constants, narrowing shifts,
// shift-insert, fixed-point conversions, lane loads, extracts. Results printed as hex.
use core::arch::aarch64::*;
use core::mem::transmute;

fn hq<T>(name: &str, v: T) {
    let b: [u8; 16] = unsafe { core::mem::transmute_copy(&v) };
    println!("{name}: {:032x}", u128::from_le_bytes(b));
}
fn hd<T>(name: &str, v: T) {
    let b: [u8; 8] = unsafe { core::mem::transmute_copy(&v) };
    println!("{name}: {:016x}", u64::from_le_bytes(b));
}

fn main() {
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for round in 0..3 {
        println!("round {round}");
        let (p, q, t) = (next(), next(), next());
        unsafe {
            let a: int16x8_t = transmute([p, q]);
            let b: int16x8_t = transmute([q, t]);
            let ua: uint32x4_t = transmute([t, p]);
            let a8: int8x8_t = transmute(p);
            let b8: int8x8_t = transmute(q);
            let u8a: uint8x16_t = transmute([p, t]);
            hq("vsliq_n_s16::<3>", vsliq_n_s16::<3>(a, b));
            hq("vsriq_n_s16::<5>", vsriq_n_s16::<5>(a, b));
            hd("vsli_n_s8::<7>", vsli_n_s8::<7>(a8, b8));
            hd("vsri_n_s8::<1>", vsri_n_s8::<1>(a8, b8));
            hd("vqshrn_n_s16::<4>", vqshrn_n_s16::<4>(a));
            hd("vqrshrn_n_s16::<8>", vqrshrn_n_s16::<8>(a));
            hd("vqshrun_n_s16::<2>", vqshrun_n_s16::<2>(a));
            hd("vrshrn_n_s16::<3>", vrshrn_n_s16::<3>(a));
            hd("vqrshrun_n_s16::<6>", vqrshrun_n_s16::<6>(a));
            hd("vqshrn_n_u32::<9>", vqshrn_n_u32::<9>(ua));
            hq("vqshlq_n_s16::<5>", vqshlq_n_s16::<5>(a));
            hq("vqshluq_n_s16::<3>", vqshluq_n_s16::<3>(a));
            hq("vrshrq_n_s16::<4>", vrshrq_n_s16::<4>(a));
            hq("vrsraq_n_u8::<2>", vrsraq_n_u8::<2>(u8a, u8a));
            hq("vshrq_n_u32::<31>", vshrq_n_u32::<31>(ua));
            hq("vshlq_n_s16::<15>", vshlq_n_s16::<15>(a));
            let f: float32x4_t = vcvtq_f32_s32(transmute(a));
            hq("vcvtq_n_s32_f32::<4>", vcvtq_n_s32_f32::<4>(f));
            hq("vcvtq_n_f32_u32::<16>", vcvtq_n_f32_u32::<16>(ua));
            hq("vcvtq_n_u32_f32::<1>", vcvtq_n_u32_f32::<1>(f));
            println!("vcvts_n_f32_s32::<3> {:x}", vcvts_n_f32_s32::<3>(p as i32).to_bits());
            println!("vcvtd_n_s64_f64::<10> {}", vcvtd_n_s64_f64::<10>((p as i32) as f64 / 7.0));
            hq("vextq_s16::<3>", vextq_s16::<3>(a, b));
            hd("vext_s8::<5>", vext_s8::<5>(a8, b8));
            println!("vgetq_lane_s16::<6> {}", vgetq_lane_s16::<6>(a));
            hq("vsetq_lane_s16::<2>", vsetq_lane_s16::<2>(77, a));
            hq("vdupq_laneq_s16::<5>", vdupq_laneq_s16::<5>(a));
            hq("vmulq_laneq_s16::<1>", vmulq_laneq_s16::<1>(a, b));
            hq("vqdmulhq_laneq_s16::<7>", vqdmulhq_laneq_s16::<7>(a, b));
            let buf: [i16; 8] = transmute(b);
            hq("vld1q_lane_s16::<4>", vld1q_lane_s16::<4>(&buf[3], a));
            let pair = vld2q_lane_s16::<1>(buf.as_ptr(), int16x8x2_t(a, b));
            hq("vld2q_lane_s16.0", pair.0);
            hq("vld2q_lane_s16.1", pair.1);
            let mut out = [0i16; 24];
            vst3q_lane_s16::<6>(out.as_mut_ptr(), int16x8x3_t(a, b, a));
            println!("vst3q_lane_s16 {:?}", &out[..3]);
            hq("vcopyq_laneq_s16::<0,7>", vcopyq_laneq_s16::<0, 7>(a, b));
            hq("vrev64q_s16", vrev64q_s16(a));
            hq("vzip1q_s16", vzip1q_s16(a, b));
            hq("vuzp2q_s16", vuzp2q_s16(a, b));
            hq("vtrn1q_s16", vtrn1q_s16(a, b));
        }
    }
}
