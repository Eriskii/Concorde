//! Digests of large outputs (the front's digest, the stage hashes of `CONCORDE_BODY_HASH`): 128 bits from AES rounds,
//! eight 16-byte lanes over 128-byte strides, each block entering as the round key of its lane's state, the lanes
//! folded and finished with keyed rounds (as gxhash does). 67-133 GB/s on one core against FNV-1a's 0.9
//! (`concorde-silicon`'s `silicon_hash`). The keys are fixed: the same bytes always digest the same. Not a
//! cryptographic hash: a fingerprint of the compiler's own data.

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
mod hw {
    use std::arch::aarch64::*;

    /// Round keys: fractional digits of pi (Blowfish's P-array).
    const K: [[u32; 4]; 6] = [
        [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344],
        [0xA409_3822, 0x299F_31D0, 0x082E_FA98, 0xEC4E_6C89],
        [0x4528_21E6, 0x38D0_1377, 0xBE54_66CF, 0x34E9_0C6C],
        [0xC0AC_29B7, 0xC97C_50DD, 0x3F84_D5B5, 0xB547_0917],
        [0x9216_D5D9, 0x8979_FB1B, 0xD131_0BA6, 0x98DF_B5AC],
        [0x2FFD_72DB, 0xD01A_DFB7, 0xB8E1_AFED, 0x6A26_7E96],
    ];

    #[inline(always)]
    fn key(i: usize) -> uint8x16_t {
        // SAFETY: a 16-byte constant.
        unsafe { vreinterpretq_u8_u32(vld1q_u32(K[i].as_ptr())) }
    }

    /// One AES round of `s` with round key `k`.
    #[inline(always)]
    fn round(s: uint8x16_t, k: uint8x16_t) -> uint8x16_t {
        // SAFETY: the target has the AES instructions (compile-time feature).
        unsafe { vaesmcq_u8(vaeseq_u8(s, k)) }
    }

    #[inline(always)]
    fn xor(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        // SAFETY: plain NEON.
        unsafe { veorq_u8(a, b) }
    }

    #[inline(always)]
    fn ld(p: *const u8) -> uint8x16_t {
        // SAFETY: callers pass 16 readable bytes.
        unsafe { vld1q_u8(p) }
    }

    pub fn aes128(b: &[u8]) -> u128 {
        let n = b.len();
        let p = b.as_ptr();
        let mut s = [key(0), key(1), key(2), key(3), key(4), key(5), key(1), key(2)];
        let mut i = 0;
        while i + 128 <= n {
            for (l, st) in s.iter_mut().enumerate() {
                // SAFETY: `i + 128 <= n`.
                *st = round(*st, ld(unsafe { p.add(i + 16 * l) }));
            }
            i += 128;
        }
        let mut l = 0;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            s[l] = round(s[l], ld(unsafe { p.add(i) }));
            l += 1;
            i += 16;
        }
        if i < n {
            let mut t = [0u8; 16];
            t[..n - i].copy_from_slice(&b[i..]);
            s[l] = round(s[l], ld(t.as_ptr()));
        }
        let a = round(xor(s[0], s[1]), xor(s[2], s[3]));
        let c = round(xor(s[4], s[5]), xor(s[6], s[7]));
        // SAFETY: plain NEON and AES.
        unsafe {
            let len = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(n as u64), vcreate_u64(0)));
            let x = round(xor(round(a, c), len), key(3));
            let x = round(x, key(4));
            let x = veorq_u8(vaeseq_u8(x, key(5)), key(0));
            let w = vreinterpretq_u64_u8(x);
            vgetq_lane_u64::<0>(w) as u128 | (vgetq_lane_u64::<1>(w) as u128) << 64
        }
    }
}

/// 128 bits of digest of `b`.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
pub fn aes128(b: &[u8]) -> u128 {
    hw::aes128(b)
}

/// 128 bits of digest of `b` (no AES instructions: two 64-bit multiply-rotate lanes, slower, other values).
#[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
pub fn aes128(b: &[u8]) -> u128 {
    let (mut x, mut y) = (0x243F_6A88_85A3_08D3u64 ^ b.len() as u64, 0x1319_8A2E_0370_7344u64);
    for c in b.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        let w = u64::from_le_bytes(w);
        x = (x.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
        y = (y.rotate_left(29) ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    (x as u128) << 64 | y as u128
}

/// The digest of a column of plain data (integers and arrays of them), as 64 bits.
pub fn column<T: Copy>(v: &[T]) -> u64 {
    // SAFETY: plain-data columns read as bytes.
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) };
    let h = aes128(b);
    (h >> 64) as u64 ^ h as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_sensitive() {
        let a: Vec<u8> = (0..10_000u32).map(|i| (i * 31 % 251) as u8).collect();
        assert_eq!(aes128(&a), aes128(&a.clone()));
        let mut seen = std::collections::HashSet::new();
        for n in 0..300 {
            assert!(seen.insert(aes128(&a[..n])), "two prefixes of {n} bytes collide");
        }
        for i in [0, 1, 15, 16, 127, 128, 129, 9_999] {
            let mut b = a.clone();
            b[i] ^= 1;
            assert_ne!(aes128(&a), aes128(&b), "a flipped bit at {i} went unseen");
        }
        assert_ne!(column(&[0u32; 4]), column(&[0u32; 5]));
    }
}
