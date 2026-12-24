//! Machine-instruction ops: every SIMD&FP register class and register through `VLd`/`VSt`, and raw instruction words
//! fed by `VLd`/`Arg` and read back by `VSt`/`RetVal`, with expected values from Rust's own `core::arch` intrinsics.

use super::*;

/// Per-byte wrapping add (NEON `add v0.16b, v1.16b, v2.16b`), in little-endian lane order.
fn wrapping_add_bytes(a: u128, b: u128) -> u128 {
    let mut out = 0u128;
    for i in 0..16 {
        let v = (a >> (8 * i)) as u8;
        let w = (b >> (8 * i)) as u8;
        out |= u128::from(v.wrapping_add(w)) << (8 * i);
    }
    out
}

/// Per-byte signed saturating add (NEON `sqadd v0.8b, v3.8b, v4.8b`), in little-endian lane order.
fn saturating_add_s8(a: u64, b: u64) -> u64 {
    let mut out = 0u64;
    for i in 0..8 {
        let v = (a >> (8 * i)) as u8 as i8;
        let w = (b >> (8 * i)) as u8 as i8;
        out |= u64::from(v.saturating_add(w) as u8) << (8 * i);
    }
    out
}

pub(super) fn vec_tests(c: &mut Ck) {
    let (src, dst) = (c.b.slot_bytes(64, 16), c.b.slot_bytes(64, 16));
    let (ps, pd) = (c.s(TY_PTR, 0), c.s(TY_PTR, 1));
    c.b.frame_addr(ps, src);
    c.b.frame_addr(pd, dst);
    let pat = |k: u32| 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210u128.rotate_left(8 * k);
    for (ty, sz) in [(TY_I8, 1u32), (TY_I16, 2), (TY_I32, 4), (TY_I64, 8), (TY_I128, 16), (TY_F32, 4), (TY_F64, 8)] {
        for k in 0..8u8 {
            let v = pat(k as u32 + sz);
            for w in 0..2u32 {
                let x = c.put(TY_I64, 0, v >> (64 * w));
                c.b.store(TY_I64, ps, x, 16 + 8 * w);
                let z = c.put(TY_I64, 0, 0);
                c.b.store(TY_I64, pd, z, 32 + 8 * w);
            }
            c.b.vld(ty, k, ps, 16);
            c.b.vst(ty, k, pd, 32);
            for w in 0..2u32 {
                let d = c.s(TY_I64, 2);
                c.b.load(TY_I64, d, pd, 32 + 8 * w);
                let keep = if sz >= 16 { u128::MAX } else { (1u128 << (8 * sz)) - 1 };
                c.check(format!("vld/vst ty{ty} v{k} word{w}"), TY_I64, d, ((v & keep) >> (64 * w)) & mask(TY_I64));
            }
        }
    }
    // `add v0.16b, v1.16b, v2.16b` and `sqadd v0.8b, v3.8b, v4.8b` on registers loaded by `VLd`.
    let (a, b) = (0x7F80_FF01_0203_7E7F_8081_C0D0_E0F0_FF00u128, 0x0101_0101_8080_7F7F_FEFE_0102_0304_FFFFu128);
    let add = wrapping_add_bytes(a, b);
    let sqa = saturating_add_s8(a as u64, b as u64);
    for (w, v) in [(0u32, a), (2, b)] {
        for h in 0..2u32 {
            let x = c.put(TY_I64, 0, v >> (64 * h));
            c.b.store(TY_I64, ps, x, 8 * (w + h));
        }
    }
    c.b.vld(TY_I128, 1, ps, 0);
    c.b.vld(TY_I128, 2, ps, 16);
    c.b.insn(0x4E22_8420);
    c.b.vst(TY_I128, 0, pd, 0);
    c.b.vld(TY_I64, 3, ps, 0);
    c.b.vld(TY_I64, 4, ps, 16);
    c.b.insn(0x0E24_0C60);
    c.b.vst(TY_I64, 0, pd, 16);
    for (off, v) in [(0u32, add as u64), (8, (add >> 64) as u64), (16, sqa)] {
        let d = c.s(TY_I64, 2);
        c.b.load(TY_I64, d, pd, off);
        c.check(format!("insn vector word at {off}"), TY_I64, d, v as u128);
    }
    // `crc32cb w0, w0, w1` with the operands in general registers (`Arg`) and the result read by `RetVal`.
    for (crc, byte) in [(0u32, 0u8), (0xFFFF_FFFF, 0x5A), (0x1234_5678, 0xFF)] {
        let x = c.put(TY_I32, 0, crc as u128);
        let y = c.put(TY_I8, 1, byte as u128);
        c.b.op(OP_ARG, TY_I32, 0, 0, x, 0);
        c.b.op(OP_ARG, TY_I8, 1, 0, y, 0);
        c.b.insn(0x1AC1_5000);
        let d = c.s(TY_I32, 2);
        c.b.op(OP_RETVAL, TY_I32, 0, d, 0, 0);
        // CRC-32C (Castagnoli) byte update, as the aarch64 `crc32cb` instruction computes it: no initial/final
        // complement, the byte is XORed into the running state's low byte.
        let e = {
            let mut c = crc ^ u32::from(byte);
            for _ in 0..8 {
                c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 };
            }
            c
        };
        c.check(format!("crc32cb {crc:#x} {byte:#x}"), TY_I32, d, e as u128);
    }
}
