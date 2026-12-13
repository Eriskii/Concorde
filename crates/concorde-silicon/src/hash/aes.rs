//! Hashing with the AES round instructions (`aese` + `aesmc`, fused: one round of SubBytes, ShiftRows and MixColumns
//! on 16 bytes; on the M5 Pro's cores 2 cycles of latency and four in flight per cycle, `examples/silicon_insn.rs`), in
//! the manner of gxhash: input blocks enter as the round key of a running state, eight states run side by side over
//! 128-byte strides, and the states are folded and finished with keyed rounds. The keys are fixed (digits of pi): the
//! same input always hashes the same. Not a cryptographic hash (anyone who knows the keys can make collisions); a
//! digest of Concorde's own outputs and a table hash.

use super::base::key_words;

#[cfg(target_feature = "aes")]
mod hw {
    use std::arch::aarch64::*;

    /// Round keys (fractional digits of pi, as in Blowfish's P-array).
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

    /// One AES round of `s` with round key `k` (AddRoundKey first, as `aese` does).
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

    #[inline(always)]
    fn words(lo: u64, hi: u64) -> uint8x16_t {
        // SAFETY: plain NEON.
        unsafe { vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi))) }
    }

    #[inline(always)]
    fn out(s: uint8x16_t) -> u128 {
        // SAFETY: plain NEON.
        let (lo, hi) = unsafe {
            let w = vreinterpretq_u64_u8(s);
            (vgetq_lane_u64::<0>(w), vgetq_lane_u64::<1>(w))
        };
        lo as u128 | (hi as u128) << 64
    }

    /// Three rounds on a state whose input is already in it: the finish of every hash here.
    #[inline(always)]
    fn finish(s: uint8x16_t) -> uint8x16_t {
        let s = round(s, key(3));
        let s = round(s, key(4));
        // SAFETY: plain AES; the last round without MixColumns, then the last key, as AES's final round.
        unsafe { veorq_u8(vaeseq_u8(s, key(5)), key(0)) }
    }

    /// 128 bits of hash of `b`.
    pub fn hash128(b: &[u8]) -> u128 {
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
        out(finish(xor(round(a, c), words(n as u64, 0))))
    }

    /// A text of at most 16 bytes as its two key words and length: two keyed rounds, the halves folded to 64 bits.
    #[inline(always)]
    pub fn key16(w0: u64, w1: u64, len: u64) -> u64 {
        let s = round(words(w0 ^ len, w1), key(1));
        // Two rounds: every output byte depends on every input byte after two.
        let s = round(s, key(2));
        // Fold the halves: after two rounds each column of the state depends on one byte of each column of the round
        // before, so one 32-bit column alone collided 29 times on std's 42,661 symbols (0.2 expected at random).
        // SAFETY: plain NEON.
        let (lo, hi) = unsafe {
            let w = vreinterpretq_u64_u8(s);
            (vgetq_lane_u64::<0>(w), vgetq_lane_u64::<1>(w))
        };
        let x = lo ^ hi;
        x ^ x >> 32
    }
}

#[cfg(target_feature = "aes")]
pub use hw::hash128;

/// 128 bits of hash of `b` (the digest candidate).
#[cfg(not(target_feature = "aes"))]
pub fn hash128(b: &[u8]) -> u128 {
    // No AES instructions: a portable stand-in with the same contract (not the same values).
    super::crc::crc64(b) as u128 | (super::base::load_hash(b) as u128) << 64
}

/// The lexer's `text_key` replaced by AES rounds: the same key words and length, 32 bits out.
#[inline(always)]
pub fn text_key(b: &[u8], lo: usize, len: usize) -> u32 {
    let (w0, w1) = key_words(b, lo, len);
    #[cfg(target_feature = "aes")]
    {
        if len <= 16 {
            return hw::key16(w0, w1, len as u64) as u32;
        }
        hash128(&b[lo..lo + len]) as u32
    }
    #[cfg(not(target_feature = "aes"))]
    {
        super::crc::text_key(b, lo, len) ^ (w0 ^ w1) as u32
    }
}
