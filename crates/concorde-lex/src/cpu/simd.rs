//! Byte-run scanners: first of two bytes (comments, strings), identifier characters, ASCII whitespace. NEON on
//! aarch64, portable scalar code elsewhere (x86 only has to stay possible). None reads at or past `end`.

use super::cls::{C_IDENT, C_IDENT_RBC, C_WS, CLASS};

/// First index in `[i, end)` holding `n1`, or `end`.
#[inline]
pub fn find1(b: &[u8], mut i: usize, end: usize, n1: u8) -> usize {
    debug_assert!(end <= b.len());
    #[cfg(target_arch = "aarch64")]
    if i + 16 <= end && concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        unsafe {
            let a = vdupq_n_u8(n1);
            let p = b.as_ptr();
            while i + 32 <= end {
                let m0 = vceqq_u8(vld1q_u8(p.add(i)), a);
                let m1 = vceqq_u8(vld1q_u8(p.add(i + 16)), a);
                if nibble_mask(vorrq_u8(m0, m1)) != 0 {
                    let b0 = nibble_mask(m0);
                    if b0 != 0 {
                        return i + (b0.trailing_zeros() >> 2) as usize;
                    }
                    return i + 16 + (nibble_mask(m1).trailing_zeros() >> 2) as usize;
                }
                i += 32;
            }
            if i + 16 <= end {
                let bits = nibble_mask(vceqq_u8(vld1q_u8(p.add(i)), a));
                if bits != 0 {
                    return i + (bits.trailing_zeros() >> 2) as usize;
                }
                i += 16;
            }
        }
    }
    while i < end {
        if unsafe { *b.get_unchecked(i) } == n1 {
            return i;
        }
        i += 1;
    }
    end
}

/// First index in `[i, end)` holding `n1` or `n2`, or `end`.
#[inline]
pub fn find2(b: &[u8], mut i: usize, end: usize, n1: u8, n2: u8) -> usize {
    debug_assert!(end <= b.len());
    #[cfg(target_arch = "aarch64")]
    if i + 16 <= end && concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        unsafe {
            let (a, c) = (vdupq_n_u8(n1), vdupq_n_u8(n2));
            let p = b.as_ptr();
            while i + 32 <= end {
                let v0 = vld1q_u8(p.add(i));
                let v1 = vld1q_u8(p.add(i + 16));
                let m0 = vorrq_u8(vceqq_u8(v0, a), vceqq_u8(v0, c));
                let m1 = vorrq_u8(vceqq_u8(v1, a), vceqq_u8(v1, c));
                if nibble_mask(vorrq_u8(m0, m1)) != 0 {
                    let b0 = nibble_mask(m0);
                    if b0 != 0 {
                        return i + (b0.trailing_zeros() >> 2) as usize;
                    }
                    return i + 16 + (nibble_mask(m1).trailing_zeros() >> 2) as usize;
                }
                i += 32;
            }
            if i + 16 <= end {
                let v = vld1q_u8(p.add(i));
                let m = vorrq_u8(vceqq_u8(v, a), vceqq_u8(v, c));
                let bits = nibble_mask(m);
                if bits != 0 {
                    return i + (bits.trailing_zeros() >> 2) as usize;
                }
                i += 16;
            }
        }
    }
    while i < end {
        let c = unsafe { *b.get_unchecked(i) };
        if c == n1 || c == n2 {
            return i;
        }
        i += 1;
    }
    end
}

/// A 64-bit mask with 4 bits per byte lane, set where the lane of `m` (0x00 or 0xFF per byte) is nonzero.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn nibble_mask(m: std::arch::aarch64::uint8x16_t) -> u64 {
    use std::arch::aarch64::*;
    unsafe { vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(m)))) }
}

/// First index in `[i, end)` that is not an ASCII identifier character (`[A-Za-z0-9_]`), or `end`. May stop at a
/// byte of 0x80 or more: the caller decides whether that continues the identifier.
#[inline]
pub fn skip_ident(b: &[u8], i: usize, end: usize) -> usize {
    skip_ident_with(b, i, end, concorde_cpu::Capabilities::global().has_neon())
}

/// Like [`skip_ident`] with the caller's hoisted `has_neon` flag.
#[inline(always)]
pub fn skip_ident_with(b: &[u8], mut i: usize, end: usize, neon: bool) -> usize {
    debug_assert!(end <= b.len());
    #[cfg(target_arch = "aarch64")]
    if neon && i + 16 <= end {
        use std::arch::aarch64::*;
        unsafe {
            let p = b.as_ptr();
            let v_case = vdupq_n_u8(0x20);
            let v_a = vdupq_n_u8(b'a');
            let v_26 = vdupq_n_u8(26);
            let v_0 = vdupq_n_u8(b'0');
            let v_10 = vdupq_n_u8(10);
            let v_under = vdupq_n_u8(b'_');
            while i + 16 <= end {
                let v = vld1q_u8(p.add(i));
                let alpha = vcltq_u8(vsubq_u8(vorrq_u8(v, v_case), v_a), v_26);
                let digit = vcltq_u8(vsubq_u8(v, v_0), v_10);
                let under = vceqq_u8(v, v_under);
                let stop = vmvnq_u8(vorrq_u8(vorrq_u8(alpha, digit), under));
                let bits = nibble_mask(stop);
                if bits != 0 {
                    return i + (bits.trailing_zeros() >> 2) as usize;
                }
                i += 16;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = neon;
    while i < end {
        let c = unsafe { *b.get_unchecked(i) };
        if !(CLASS[c as usize] == C_IDENT || CLASS[c as usize] == C_IDENT_RBC || c.is_ascii_digit()) {
            return i;
        }
        i += 1;
    }
    end
}

/// First index in `[i, end)` that is not ASCII whitespace (space, tab, newline, vertical tab, form feed, return),
/// or `end`.
#[inline]
pub fn skip_ws(b: &[u8], i: usize, end: usize) -> usize {
    if i < end && CLASS[unsafe { *b.get_unchecked(i) } as usize] != C_WS {
        return i;
    }
    skip_ws_with(b, i, end, concorde_cpu::Capabilities::global().has_neon())
}

/// Like [`skip_ws`] with the caller's hoisted `has_neon` flag.
#[inline(always)]
pub fn skip_ws_with(b: &[u8], mut i: usize, end: usize, neon: bool) -> usize {
    debug_assert!(end <= b.len());
    #[cfg(target_arch = "aarch64")]
    if neon && i + 16 <= end {
        use std::arch::aarch64::*;
        unsafe {
            let p = b.as_ptr();
            let v_sp = vdupq_n_u8(b' ');
            let v_9 = vdupq_n_u8(9);
            let v_5 = vdupq_n_u8(5);
            while i + 16 <= end {
                let v = vld1q_u8(p.add(i));
                let ws = vorrq_u8(vceqq_u8(v, v_sp), vcltq_u8(vsubq_u8(v, v_9), v_5));
                let bits = nibble_mask(vmvnq_u8(ws));
                if bits != 0 {
                    return i + (bits.trailing_zeros() >> 2) as usize;
                }
                i += 16;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = neon;
    while i < end {
        if CLASS[unsafe { *b.get_unchecked(i) } as usize] != C_WS {
            return i;
        }
        i += 1;
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave142_simd_scanners_match_scalar_across_all_lengths_and_positions() {
        for n in 0..=97usize {
            let mut buf = vec![b'x'; n];
            assert_eq!(find1(&buf, 0, n, b'\n'), n);
            assert_eq!(find2(&buf, 0, n, b'"', b'\\'), n);
            assert_eq!(skip_ident_with(&buf, 0, n, true), n);
            assert_eq!(skip_ident_with(&buf, 0, n, false), n);
            for pos in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, n.saturating_sub(1)] {
                if pos < n {
                    buf[pos] = b'\n';
                    assert_eq!(find1(&buf, 0, n, b'\n'), pos, "find1 n={n} pos={pos}");
                    assert_eq!(find2(&buf, 0, n, b'\r', b'\n'), pos, "find2 n={n} pos={pos}");
                    assert_eq!(skip_ident_with(&buf, 0, n, true), pos, "ident neon n={n} pos={pos}");
                    assert_eq!(skip_ident_with(&buf, 0, n, false), pos, "ident scalar n={n} pos={pos}");
                    buf[pos] = b'x';
                }
            }
            let mut ws = vec![b' '; n];
            if n > 3 {
                ws[1] = b'\t';
                ws[2] = b'\n';
                ws[3] = b'\r';
            }
            assert_eq!(skip_ws(&ws, 0, n), n);
            assert_eq!(skip_ws_with(&ws, 0, n, false), n);
            for pos in [0, 1, 2, 15, 16, 17, 31, 32, 63, n.saturating_sub(1)] {
                if pos < n {
                    let saved = ws[pos];
                    ws[pos] = b'a';
                    assert_eq!(skip_ws(&ws, 0, n), pos, "ws neon n={n} pos={pos}");
                    assert_eq!(skip_ws_with(&ws, 0, n, false), pos, "ws scalar n={n} pos={pos}");
                    ws[pos] = saved;
                }
            }
        }
    }
}
