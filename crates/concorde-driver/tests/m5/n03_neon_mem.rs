// NEON structured loads and stores (ld1-4, ld2r-4r, st1-4, x2-x4 forms) and table lookups (tbl/tbx 1-4 registers).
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
    let mut data = [0u8; 256];
    let mut s = 12345u32;
    for d in data.iter_mut() {
        s = s.wrapping_mul(1103515245).wrapping_add(12345);
        *d = (s >> 16) as u8;
    }
    unsafe {
        let p = data.as_ptr();
        let v2 = vld2q_u8(p);
        hq("vld2q_u8.0", v2.0);
        hq("vld2q_u8.1", v2.1);
        let v3 = vld3_u16(p as *const u16);
        hd("vld3_u16.0", v3.0);
        hd("vld3_u16.2", v3.2);
        let v4 = vld4q_f32(p as *const f32);
        hq("vld4q_f32.3", v4.3);
        let r = vld2q_dup_u32(p.add(7) as *const u32);
        hq("vld2q_dup_u32.1", r.1);
        let r4 = vld4_dup_s8(p.add(3) as *const i8);
        hd("vld4_dup_s8.3", r4.3);
        let x2 = vld1q_u8_x2(p.add(16));
        hq("vld1q_u8_x2.1", x2.1);
        let x4 = vld1q_u64_x4(p as *const u64);
        hq("vld1q_u64_x4.3", x4.3);
        let mut out = [0u8; 128];
        vst2q_u8(out.as_mut_ptr(), v2);
        println!("vst2q_u8 {:?}", &out[..20]);
        vst4q_f32(out.as_mut_ptr() as *mut f32, v4);
        println!("vst4q_f32 {:?}", &out[40..64]);
        vst1q_u8_x3(out.as_mut_ptr(), uint8x16x3_t(x2.0, x2.1, v2.0));
        println!("vst1q_u8_x3 {:?}", &out[30..48]);
        vst3_u16(out.as_mut_ptr() as *mut u16, v3);
        println!("vst3_u16 {:?}", &out[..24]);
        let t0: uint8x16_t = vld1q_u8(p.add(64));
        let t1: uint8x16_t = vld1q_u8(p.add(80));
        let t2: uint8x16_t = vld1q_u8(p.add(96));
        let t3: uint8x16_t = vld1q_u8(p.add(112));
        let idx: uint8x16_t = vandq_u8(vld1q_u8(p.add(128)), vdupq_n_u8(127));
        let idx8: uint8x8_t = vget_low_u8(idx);
        hq("vqtbl1q_u8", vqtbl1q_u8(t0, idx));
        hq("vqtbl2q_u8", vqtbl2q_u8(uint8x16x2_t(t0, t1), idx));
        hq("vqtbl3q_u8", vqtbl3q_u8(uint8x16x3_t(t0, t1, t2), idx));
        hq("vqtbl4q_u8", vqtbl4q_u8(uint8x16x4_t(t0, t1, t2, t3), idx));
        hd("vqtbl2_u8", vqtbl2_u8(uint8x16x2_t(t0, t1), idx8));
        hq("vqtbx1q_u8", vqtbx1q_u8(t3, t0, idx));
        hq("vqtbx4q_u8", vqtbx4q_u8(t2, uint8x16x4_t(t0, t1, t2, t3), idx));
        hd("vtbl2_u8", vtbl2_u8(uint8x8x2_t(vget_low_u8(t0), vget_high_u8(t0)), idx8));
        hd("vtbx1_u8", vtbx1_u8(vget_low_u8(t1), vget_low_u8(t0), idx8));
        hd("vtbx3_u8", vtbx3_u8(vget_low_u8(t1), uint8x8x3_t(vget_low_u8(t0), vget_high_u8(t0), vget_low_u8(t2)), idx8));
        let w: [u8; 16] = transmute(vqtbl1q_u8(t1, idx));
        println!("sum {}", w.iter().map(|&x| x as u32).sum::<u32>());
    }
}
