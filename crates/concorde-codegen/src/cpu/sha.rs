//! SHA-256 for the CodeDirectory page hashes (twin of `cg_sha_pages`).

#![allow(clippy::chunks_exact_to_as_chunks, clippy::needless_range_loop)]

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
    0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
    0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

const H0: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];

/// One compression using the ARMv8 SHA-2 instructions (all Apple silicon has them), 64 rounds in 16 steps of four.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2")]
unsafe fn block_hw(h: &mut [u32; 8], blk: &[u32; 16]) {
    use std::arch::aarch64::*;
    unsafe {
        let mut s0 = vld1q_u32(h.as_ptr());
        let mut s1 = vld1q_u32(h.as_ptr().add(4));
        let (a0, a1) = (s0, s1);
        let mut m = [
            vld1q_u32(blk.as_ptr()),
            vld1q_u32(blk.as_ptr().add(4)),
            vld1q_u32(blk.as_ptr().add(8)),
            vld1q_u32(blk.as_ptr().add(12)),
        ];
        for i in 0..16 {
            let w = m[i & 3];
            let wk = vaddq_u32(w, vld1q_u32(K.as_ptr().add(4 * i)));
            let t = s0;
            s0 = vsha256hq_u32(s0, s1, wk);
            s1 = vsha256h2q_u32(s1, t, wk);
            if i < 12 {
                // next message words: m[i&3] <- schedule of m[i&3], m[(i+1)&3], m[(i+2)&3], m[(i+3)&3]
                m[i & 3] = vsha256su1q_u32(vsha256su0q_u32(m[i & 3], m[(i + 1) & 3]), m[(i + 2) & 3], m[(i + 3) & 3]);
            }
        }
        vst1q_u32(h.as_mut_ptr(), vaddq_u32(s0, a0));
        vst1q_u32(h.as_mut_ptr().add(4), vaddq_u32(s1, a1));
    }
}

fn block(h: &mut [u32; 8], w: &mut [u32; 16]) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("sha2") {
        unsafe { block_hw(h, w) };
        return;
    }
    block_soft(h, w)
}

fn block_soft(h: &mut [u32; 8], w: &mut [u32; 16]) {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for i in 0..64 {
        let j = i & 15;
        if i >= 16 {
            let (w15, w2) = (w[(j + 1) & 15], w[(j + 14) & 15]);
            w[j] = w[j]
                .wrapping_add(w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3))
                .wrapping_add(w[(j + 9) & 15])
                .wrapping_add(w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10));
        }
        let t1 = hh
            .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
            .wrapping_add(g ^ (e & (f ^ g)))
            .wrapping_add(K[i])
            .wrapping_add(w[j]);
        let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22)).wrapping_add((a & b) | (c & (a | b)));
        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
        *x = x.wrapping_add(y);
    }
}

/// SHA-256 of `data` (length a multiple of 4, at most 4096 here, but any length works).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = H0;
    let mut w = [0u32; 16];
    let mut chunks = data.chunks_exact(64);
    for c in &mut chunks {
        for (j, q) in c.chunks_exact(4).enumerate() {
            w[j] = u32::from_be_bytes([q[0], q[1], q[2], q[3]]);
        }
        block(&mut h, &mut w);
    }
    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let n = if rem.len() >= 56 { 128 } else { 64 };
    tail[n - 8..n].copy_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for blk in tail[..n].chunks_exact(64) {
        for (j, q) in blk.chunks_exact(4).enumerate() {
            w[j] = u32::from_be_bytes([q[0], q[1], q[2], q[3]]);
        }
        block(&mut h, &mut w);
    }
    let mut out = [0u8; 32];
    for (i, x) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::sha256;

    fn hex(d: [u8; 32]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn known_vectors() {
        assert_eq!(hex(sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(hex(sha256(&[b'a'; 1000])), "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
        // 56..63 byte tails need a second padding block.
        let mut h1 = super::H0;
        let mut h2 = super::H0;
        let mut w: [u32; 16] = std::array::from_fn(|i| (i as u32).wrapping_mul(0x9E37_79B9));
        let mut w2 = w;
        super::block_soft(&mut h1, &mut w);
        super::block(&mut h2, &mut w2);
        assert_eq!(h1, h2);
        assert_eq!(hex(sha256(&[0u8; 60])), "5dcc1b5872dd9ff1c234501f1fefda01f664164e1583c3e1bb3dbea47588ab31");
    }
}
