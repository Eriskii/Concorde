//! NEON probes: byte classification (the lexer's first question about every byte), two-byte scans (the lexer's
//! comment and string scanner, `concorde-lex` `cpu/simd.rs`), and the scalar forms they replace. Each has a scalar
//! twin the tests compare it with.

/// Byte classes of the probe's classifier (what a lexer asks first).
pub mod class {
    pub const OTHER: u8 = 0;
    pub const WS: u8 = 1;
    pub const IDENT: u8 = 2;
    pub const DIGIT: u8 = 3;
    pub const PUNCT: u8 = 4;
    pub const QUOTE: u8 = 5;
    pub const NONASCII: u8 = 6;
}

/// The 256-entry class table (the scalar lexer's `CLASS` shape).
pub fn class_table() -> [u8; 256] {
    let mut t = [class::OTHER; 256];
    for (c, e) in t.iter_mut().enumerate() {
        let b = c as u8;
        *e = if b >= 0x80 {
            class::NONASCII
        } else if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            class::WS
        } else if b.is_ascii_alphabetic() || b == b'_' {
            class::IDENT
        } else if b.is_ascii_digit() {
            class::DIGIT
        } else if b == b'"' || b == b'\'' {
            class::QUOTE
        } else if b.is_ascii_punctuation() {
            class::PUNCT
        } else {
            class::OTHER
        };
    }
    t
}

/// Scalar: the class of every byte, by table.
pub fn classify_scalar(src: &[u8], out: &mut [u8], t: &[u8; 256]) {
    for (o, &c) in out.iter_mut().zip(src) {
        *o = t[c as usize];
    }
}

/// NEON: the class of every byte, 16 at a time, by two 64-byte table lookups (`tbl` over four registers) for ASCII
/// and a compare for the rest.
pub fn classify_neon(src: &[u8], out: &mut [u8], t: &[u8; 256]) {
    let n = src.len().min(out.len());
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let lo = uint8x16x4_t(
            vld1q_u8(t.as_ptr()),
            vld1q_u8(t.as_ptr().add(16)),
            vld1q_u8(t.as_ptr().add(32)),
            vld1q_u8(t.as_ptr().add(48)),
        );
        let hi = uint8x16x4_t(
            vld1q_u8(t.as_ptr().add(64)),
            vld1q_u8(t.as_ptr().add(80)),
            vld1q_u8(t.as_ptr().add(96)),
            vld1q_u8(t.as_ptr().add(112)),
        );
        let k64 = vdupq_n_u8(64);
        let k128 = vdupq_n_u8(128);
        let na = vdupq_n_u8(class::NONASCII);
        while i + 16 <= n {
            let v = vld1q_u8(src.as_ptr().add(i));
            // Indices past 63 give 0 in `tbl`, so the two halves are added.
            let a = vqtbl4q_u8(lo, v);
            let b = vqtbl4q_u8(hi, vsubq_u8(v, k64));
            let c = vorrq_u8(a, b);
            let r = vbslq_u8(vcgeq_u8(v, k128), na, c);
            vst1q_u8(out.as_mut_ptr().add(i), r);
            i += 16;
        }
    }
    while i < n {
        out[i] = t[src[i] as usize];
        i += 1;
    }
}

/// NEON: per 64 bytes, one bit per byte for "identifier character" and one for "whitespace" (simdjson's first
/// stage; what a lexer that finds token boundaries with bit operations reads). `masks` gets two words per 64 bytes.
pub fn class_masks_neon(src: &[u8], masks: &mut [u64]) {
    let blocks = (src.len() / 64).min(masks.len() / 2);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let bitw = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        // Bit `i` of the result is lane `i` of `m` (0x00 or 0xFF), for 64 lanes in four vectors.
        let mv = |m: [uint8x16_t; 4]| -> u64 {
            let a = vandq_u8(m[0], bitw);
            let b = vandq_u8(m[1], bitw);
            let c = vandq_u8(m[2], bitw);
            let d = vandq_u8(m[3], bitw);
            let ab = vpaddq_u8(a, b);
            let cd = vpaddq_u8(c, d);
            let abcd = vpaddq_u8(ab, cd);
            let s = vpaddq_u8(abcd, abcd);
            vgetq_lane_u64::<0>(vreinterpretq_u64_u8(s))
        };
        for blk in 0..blocks {
            let p = src.as_ptr().add(blk * 64);
            let v = [vld1q_u8(p), vld1q_u8(p.add(16)), vld1q_u8(p.add(32)), vld1q_u8(p.add(48))];
            let ident = v.map(|x| {
                let alpha = vcltq_u8(vsubq_u8(vorrq_u8(x, vdupq_n_u8(0x20)), vdupq_n_u8(b'a')), vdupq_n_u8(26));
                let digit = vcltq_u8(vsubq_u8(x, vdupq_n_u8(b'0')), vdupq_n_u8(10));
                vorrq_u8(vorrq_u8(alpha, digit), vceqq_u8(x, vdupq_n_u8(b'_')))
            });
            let ws =
                v.map(|x| vorrq_u8(vceqq_u8(x, vdupq_n_u8(b' ')), vcltq_u8(vsubq_u8(x, vdupq_n_u8(9)), vdupq_n_u8(5))));
            masks[2 * blk] = mv(ident);
            masks[2 * blk + 1] = mv(ws);
        }
    }
}

/// Scalar twin of `class_masks_neon`.
pub fn class_masks_scalar(src: &[u8], masks: &mut [u64]) {
    let blocks = (src.len() / 64).min(masks.len() / 2);
    for blk in 0..blocks {
        let (mut id, mut ws) = (0u64, 0u64);
        for k in 0..64 {
            let c = src[blk * 64 + k];
            if c.is_ascii_alphanumeric() || c == b'_' {
                id |= 1 << k;
            }
            if c == b' ' || (9..=13).contains(&c) {
                ws |= 1 << k;
            }
        }
        masks[2 * blk] = id;
        masks[2 * blk + 1] = ws;
    }
}

/// Scalar: first index in `b` holding `n1` or `n2`, or `b.len()`.
pub fn find2_scalar(b: &[u8], n1: u8, n2: u8) -> usize {
    b.iter().position(|&c| c == n1 || c == n2).unwrap_or(b.len())
}

/// NEON (the lexer's `find2`): 16 bytes a step, the match mask narrowed to 4 bits per lane.
pub fn find2_neon(b: &[u8], n1: u8, n2: u8) -> usize {
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let (a, c) = (vdupq_n_u8(n1), vdupq_n_u8(n2));
        while i + 16 <= b.len() {
            let v = vld1q_u8(b.as_ptr().add(i));
            let m = vorrq_u8(vceqq_u8(v, a), vceqq_u8(v, c));
            let bits = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(m))));
            if bits != 0 {
                return i + (bits.trailing_zeros() >> 2) as usize;
            }
            i += 16;
        }
    }
    i + find2_scalar(&b[i..], n1, n2)
}

/// NEON, 64 bytes a step (four compares OR-ed before one test): the unrolled form.
pub fn find2_neon64(b: &[u8], n1: u8, n2: u8) -> usize {
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let (a, c) = (vdupq_n_u8(n1), vdupq_n_u8(n2));
        while i + 64 <= b.len() {
            let p = b.as_ptr().add(i);
            let m = |x: uint8x16_t| vorrq_u8(vceqq_u8(x, a), vceqq_u8(x, c));
            let (m0, m1, m2, m3) =
                (m(vld1q_u8(p)), m(vld1q_u8(p.add(16))), m(vld1q_u8(p.add(32))), m(vld1q_u8(p.add(48))));
            let any = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
            if vmaxvq_u8(any) != 0 {
                return i + find2_neon(&b[i..i + 64], n1, n2);
            }
            i += 64;
        }
    }
    i + find2_neon(&b[i..], n1, n2)
}
