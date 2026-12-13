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

/// Today's newline index (`concorde-lower` `caller.rs` `newlines`, verbatim): pushes `at + i` for every newline
/// `s[i]`, eight bytes at a time. A lowering context builds one table per file it names a location in; the std hello
/// build calls it 1,095 times over 61 MB (13.1 ms of CPU, measured with a counter).
pub fn newlines_swar(s: &[u8], at: u32, out: &mut Vec<u32>) {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let (chunks, tail) = s.as_chunks::<8>();
    let mut i = 0u32;
    for c in chunks {
        let x = u64::from_le_bytes(*c) ^ (ONES * b'\n' as u64);
        // A byte of `x` is zero exactly where `c` has a newline; this marks the high bit of exactly those bytes.
        let mut z = !(((x & !HIGH) + !HIGH) | x) & HIGH;
        while z != 0 {
            out.push(at + i + z.trailing_zeros() / 8);
            z &= z - 1;
        }
        i += 8;
    }
    for (k, &b) in tail.iter().enumerate() {
        if b == b'\n' {
            out.push(at + i + k as u32);
        }
    }
}

/// The same index with NEON: the newlines counted first (`count_newlines_neon`, about 60 GB/s) so the output is
/// reserved once; then per 64 bytes one 64-bit mask (a bit per byte), skipped when zero (about 3 of 4 blocks of std's
/// sources), else four positions written without a branch (std's lines average 38 bytes: rarely more than four per
/// block) and the count advanced by the mask's population (simdjson's way of flattening bits).
pub fn newlines_neon(s: &[u8], at: u32, out: &mut Vec<u32>) {
    let total = count_newlines_neon(s);
    out.reserve(total + 4);
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let nl = vdupq_n_u8(b'\n');
        let bitw = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let mut n = out.len();
        let dst = out.as_mut_ptr();
        while i + 64 <= s.len() {
            let p = s.as_ptr().add(i);
            let m0 = vandq_u8(vceqq_u8(vld1q_u8(p), nl), bitw);
            let m1 = vandq_u8(vceqq_u8(vld1q_u8(p.add(16)), nl), bitw);
            let m2 = vandq_u8(vceqq_u8(vld1q_u8(p.add(32)), nl), bitw);
            let m3 = vandq_u8(vceqq_u8(vld1q_u8(p.add(48)), nl), bitw);
            let s4 = vpaddq_u8(vpaddq_u8(m0, m1), vpaddq_u8(m2, m3));
            let mut mask = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(s4, s4)));
            if mask != 0 {
                let cnt = mask.count_ones() as usize;
                let base = at + i as u32;
                // SAFETY: `total + 4` entries are reserved; entries past `cnt` are overwritten or cut by `set_len`.
                for k in 0..4 {
                    *dst.add(n + k) = base + mask.trailing_zeros();
                    mask &= mask.wrapping_sub(1);
                }
                let mut k = 4;
                while mask != 0 {
                    *dst.add(n + k) = base + mask.trailing_zeros();
                    mask &= mask - 1;
                    k += 1;
                }
                n += cnt;
            }
            i += 64;
        }
        // SAFETY: the first `n` entries are written.
        out.set_len(n);
    }
    for (k, &b) in s[i..].iter().enumerate() {
        if b == b'\n' {
            out.push(at + (i + k) as u32);
        }
    }
}

/// Today's line count before a byte (`concorde-expand` `driver/files.rs` `locate`, and `procmacro/services.rs`): the
/// newlines of `text`, one byte at a time.
pub fn count_newlines_scalar(text: &[u8]) -> usize {
    text.iter().filter(|&&b| b == b'\n').count()
}

/// The same count with NEON: compare, accumulate per-lane counts (at most 255 steps), sum.
pub fn count_newlines_neon(text: &[u8]) -> usize {
    let mut i = 0usize;
    let mut total = 0usize;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let nl = vdupq_n_u8(b'\n');
        while i + 16 <= text.len() {
            let steps = ((text.len() - i) / 16).min(255);
            let mut acc = vdupq_n_u8(0);
            for _ in 0..steps {
                // A match is 0xFF: subtracting it adds one.
                acc = vsubq_u8(acc, vceqq_u8(vld1q_u8(text.as_ptr().add(i)), nl));
                i += 16;
            }
            total += vaddlvq_u8(acc) as usize;
        }
    }
    total + count_newlines_scalar(&text[i..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newlines_agree() {
        let mut s = vec![b'a'; 300];
        for k in [0usize, 5, 15, 16, 31, 63, 64, 100, 127, 128, 200, 299] {
            s[k] = b'\n';
        }
        for len in [0usize, 7, 8, 63, 64, 65, 128, 300] {
            let (mut a, mut b) = (vec![], vec![]);
            newlines_swar(&s[..len], 3, &mut a);
            newlines_neon(&s[..len], 3, &mut b);
            assert_eq!(a, b, "len {len}");
        }
    }
}
