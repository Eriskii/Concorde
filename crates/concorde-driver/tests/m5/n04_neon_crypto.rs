// Cryptography and checksum intrinsics: AES rounds, SHA-1/SHA-256/SHA-512 steps, SHA-3 helpers, polynomial
// multiplication, CRC32 (not SM3/SM4: this machine lacks them).
use core::arch::aarch64::*;
use core::mem::transmute;

fn hq<T>(name: &str, v: T) {
    let b: [u8; 16] = unsafe { core::mem::transmute_copy(&v) };
    println!("{name}: {:032x}", u128::from_le_bytes(b));
}

fn main() {
    let mut s = 0xDEAD_BEEF_CAFE_F00Du64;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        s
    };
    for round in 0..3 {
        println!("round {round}");
        let (a, b, c) = ([next(), next()], [next(), next()], [next(), next()]);
        unsafe {
            let (ua, ub, uc): (uint8x16_t, uint8x16_t, uint8x16_t) = (transmute(a), transmute(b), transmute(c));
            hq("vaeseq_u8", vaeseq_u8(ua, ub));
            hq("vaesdq_u8", vaesdq_u8(ua, ub));
            hq("vaesmcq_u8", vaesmcq_u8(ua));
            hq("vaesimcq_u8", vaesimcq_u8(ua));
            let (wa, wb, wc): (uint32x4_t, uint32x4_t, uint32x4_t) = (transmute(a), transmute(b), transmute(c));
            hq("vsha1cq_u32", vsha1cq_u32(wa, a[0] as u32, wb));
            hq("vsha1mq_u32", vsha1mq_u32(wa, a[1] as u32, wb));
            hq("vsha1pq_u32", vsha1pq_u32(wa, b[0] as u32, wb));
            println!("vsha1h_u32 {}", vsha1h_u32(c[0] as u32));
            hq("vsha1su0q_u32", vsha1su0q_u32(wa, wb, wc));
            hq("vsha1su1q_u32", vsha1su1q_u32(wa, wb));
            hq("vsha256hq_u32", vsha256hq_u32(wa, wb, wc));
            hq("vsha256h2q_u32", vsha256h2q_u32(wa, wb, wc));
            hq("vsha256su0q_u32", vsha256su0q_u32(wa, wb));
            hq("vsha256su1q_u32", vsha256su1q_u32(wa, wb, wc));
            let (da, db, dc): (uint64x2_t, uint64x2_t, uint64x2_t) = (transmute(a), transmute(b), transmute(c));
            hq("vsha512hq_u64", vsha512hq_u64(da, db, dc));
            hq("vsha512h2q_u64", vsha512h2q_u64(da, db, dc));
            hq("vsha512su0q_u64", vsha512su0q_u64(da, db));
            hq("vsha512su1q_u64", vsha512su1q_u64(da, db, dc));
            hq("veor3q_u8", veor3q_u8(ua, ub, uc));
            hq("vbcaxq_u32", vbcaxq_u32(wa, wb, wc));
            hq("vrax1q_u64", vrax1q_u64(da, db));
            hq("vxarq_u64::<17>", vxarq_u64::<17>(da, db));
            println!("vmull_p64 {:032x}", vmull_p64(a[0], b[1]));
            hq("vmull_p8", vmull_p8(transmute(a[0]), transmute(b[0])));
            hq("vmulq_p8", vmulq_p8(transmute(a), transmute(c)));
            println!("crc32b {:08x}", __crc32b(a[0] as u32, b[0] as u8));
            println!("crc32h {:08x}", __crc32h(a[0] as u32, b[0] as u16));
            println!("crc32w {:08x}", __crc32w(a[0] as u32, b[0] as u32));
            println!("crc32d {:08x}", __crc32d(a[0] as u32, b[0]));
            println!("crc32cb {:08x}", __crc32cb(a[1] as u32, c[0] as u8));
            println!("crc32cd {:08x}", __crc32cd(a[1] as u32, c[1]));
        }
    }
}
