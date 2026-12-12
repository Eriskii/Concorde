// NEON integer intrinsics (core::arch::aarch64) on pseudo-random inputs: arithmetic, saturating, halving, pairwise,
// widening, narrowing, compares, bit operations, reductions. Each result is printed as hex.
use core::arch::aarch64::*;
use core::mem::transmute;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn q(&mut self) -> [u8; 16] {
        let (a, b) = (self.next(), self.next());
        unsafe { transmute([a, b]) }
    }
    fn d(&mut self) -> [u8; 8] {
        self.next().to_le_bytes()
    }
}

fn hq<T>(name: &str, v: T) {
    assert_eq!(core::mem::size_of::<T>(), 16);
    let b: [u8; 16] = unsafe { core::mem::transmute_copy(&v) };
    println!("{name}: {:032x}", u128::from_le_bytes(b));
}
fn hd<T>(name: &str, v: T) {
    assert_eq!(core::mem::size_of::<T>(), 8);
    let b: [u8; 8] = unsafe { core::mem::transmute_copy(&v) };
    println!("{name}: {:016x}", u64::from_le_bytes(b));
}

fn main() {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    for round in 0..4 {
        println!("round {round}");
        unsafe {
            let (a, b, c) = (r.q(), r.q(), r.q());
            let (x, y) = (r.d(), r.d());
            let a8: int8x16_t = transmute(a);
            let b8: int8x16_t = transmute(b);
            let a16: int16x8_t = transmute(a);
            let b16: int16x8_t = transmute(b);
            let a32: int32x4_t = transmute(a);
            let b32: int32x4_t = transmute(b);
            let c32: int32x4_t = transmute(c);
            let a64: int64x2_t = transmute(a);
            let b64: int64x2_t = transmute(b);
            let ua8: uint8x16_t = transmute(a);
            let ub8: uint8x16_t = transmute(b);
            let ua16: uint16x8_t = transmute(a);
            let ub16: uint16x8_t = transmute(b);
            let ua32: uint32x4_t = transmute(a);
            let ub32: uint32x4_t = transmute(b);
            let x8: int8x8_t = transmute(x);
            let y8: int8x8_t = transmute(y);
            let x16: int16x4_t = transmute(x);
            let y16: int16x4_t = transmute(y);
            let ux8: uint8x8_t = transmute(x);
            let uy8: uint8x8_t = transmute(y);
            hq("vqaddq_s8", vqaddq_s8(a8, b8));
            hq("vqsubq_s16", vqsubq_s16(a16, b16));
            hq("vqaddq_u8", vqaddq_u8(ua8, ub8));
            hq("vqsubq_u32", vqsubq_u32(ua32, ub32));
            hd("vqadd_s8", vqadd_s8(x8, y8));
            hq("vhaddq_s16", vhaddq_s16(a16, b16));
            hq("vrhaddq_u8", vrhaddq_u8(ua8, ub8));
            hq("vhsubq_s32", vhsubq_s32(a32, b32));
            hq("vabdq_s8", vabdq_s8(a8, b8));
            hq("vabdq_u16", vabdq_u16(ua16, ub16));
            hq("vmaxq_s32", vmaxq_s32(a32, b32));
            hq("vminq_u8", vminq_u8(ua8, ub8));
            hq("vpmaxq_u8", vpmaxq_u8(ua8, ub8));
            hq("vpminq_s16", vpminq_s16(a16, b16));
            hq("vpaddq_s32", vpaddq_s32(a32, b32));
            hd("vpadd_s8", vpadd_s8(x8, y8));
            hq("vmull_s8", vmull_s8(x8, y8));
            hq("vmull_u8", vmull_u8(ux8, uy8));
            hq("vmull_s16", vmull_s16(x16, y16));
            hq("vqdmulhq_s16", vqdmulhq_s16(a16, b16));
            hq("vqrdmulhq_s32", vqrdmulhq_s32(a32, b32));
            hq("vqdmull_s16", vqdmull_s16(x16, y16));
            hq("vqabsq_s8", vqabsq_s8(a8));
            hq("vqnegq_s16", vqnegq_s16(a16));
            hq("vabsq_s32", vabsq_s32(a32));
            hq("vclsq_s8", vclsq_s8(a8));
            hq("vclzq_u16", vclzq_u16(ua16));
            hq("vcntq_u8", vcntq_u8(ua8));
            hq("vrbitq_u8", vrbitq_u8(ua8));
            hq("vshlq_s8", vshlq_s8(a8, vandq_s8(b8, vdupq_n_s8(15))));
            hq("vshlq_u16", vshlq_u16(ua16, vandq_s16(b16, vdupq_n_s16(31))));
            hq("vqshlq_s32", vqshlq_s32(a32, vandq_s32(b32, vdupq_n_s32(63))));
            hq("vrshlq_s16", vrshlq_s16(a16, vorrq_s16(b16, vdupq_n_s16(-8))));
            hq("vqrshlq_u8", vqrshlq_u8(ua8, vandq_s8(b8, vdupq_n_s8(7))));
            hq("vpaddlq_s8", vpaddlq_s8(a8));
            hq("vpadalq_u16", vpadalq_u16(ua32, ub16));
            hq("vaddhn_high", vaddhn_high_s16(x8, a16, b16));
            hd("vraddhn_s32", vraddhn_s32(a32, b32));
            hd("vsubhn_s64", vsubhn_s64(a64, b64));
            hd("vqmovn_s16", vqmovn_s16(a16));
            hd("vqmovun_s16", vqmovun_s16(a16));
            hd("vqmovn_u32", vqmovn_u32(ua32));
            hq("vmovl_s8", vmovl_s8(x8));
            hq("vmlaq_s32", vmlaq_s32(a32, b32, c32));
            hq("vmlsq_s32", vmlsq_s32(a32, b32, c32));
            hq("vqdmlal_s16", vqdmlal_s16(a32, x16, y16));
            hq("vqrdmlahq_s32", vqrdmlahq_s32(a32, b32, c32));
            hq("vsqaddq_u8", vsqaddq_u8(ua8, b8));
            hq("vuqaddq_s8", vuqaddq_s8(a8, ub8));
            hq("vceqq_s8", vceqq_s8(a8, vorrq_s8(a8, vdupq_n_s8(1))));
            hq("vcgtq_s16", vcgtq_s16(a16, b16));
            hq("vcleq_u32", vcleq_u32(ua32, ub32));
            hq("vtstq_s8", vtstq_s8(a8, b8));
            hq("vbslq_u8", vbslq_u8(ua8, ub8, transmute(c)));
            hq("vbicq_s32", vbicq_s32(a32, b32));
            hq("vornq_u8", vornq_u8(ua8, ub8));
            hq("veorq_s64", veorq_s64(a64, b64));
            println!("vaddvq_u8 {}", vaddvq_u8(ua8));
            println!("vaddlvq_s16 {}", vaddlvq_s16(a16));
            println!("vmaxvq_s8 {}", vmaxvq_s8(a8));
            println!("vminvq_u16 {}", vminvq_u16(ua16));
            println!("vaddvq_s32 {}", vaddvq_s32(a32));
            println!("vaddv_s8 {}", vaddv_s8(x8));
            println!("vqaddb_s8 {}", vqaddb_s8(a[0] as i8, b[0] as i8));
            println!("vqsubd_u64 {}", vqsubd_u64(vgetq_lane_u64::<0>(transmute(a)), vgetq_lane_u64::<1>(transmute(b))));
            println!("vqdmulhs_s32 {}", vqdmulhs_s32(vgetq_lane_s32::<1>(a32), vgetq_lane_s32::<2>(b32)));
            println!("vabsd_s64 {}", vabsd_s64(vgetq_lane_s64::<0>(a64)));
            println!("vqabsb_s8 {}", vqabsb_s8(-128));
            println!("vcntd {}", vcnt_u8(ux8).as_ptr_unused());
        }
    }
}

trait Unused {
    fn as_ptr_unused(&self) -> u64;
}
impl Unused for uint8x8_t {
    fn as_ptr_unused(&self) -> u64 {
        unsafe { transmute(*self) }
    }
}
