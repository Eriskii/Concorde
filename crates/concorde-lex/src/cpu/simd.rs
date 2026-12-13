//! Byte-run scanners: first of two bytes (comments, strings), identifier characters, ASCII whitespace. NEON on
//! aarch64, portable scalar code elsewhere (x86 only has to stay possible). None reads at or past `end`.

use super::cls::{C_IDENT, C_IDENT_RBC, C_WS, CLASS};

/// First index in `[i, end)` holding `n1` or `n2`, or `end`.
#[inline]
pub fn find2(b: &[u8], mut i: usize, end: usize, n1: u8, n2: u8) -> usize {
    debug_assert!(end <= b.len());
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        unsafe {
            let (a, c) = (vdupq_n_u8(n1), vdupq_n_u8(n2));
            while i + 16 <= end {
                let v = vld1q_u8(b.as_ptr().add(i));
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
pub fn skip_ident(b: &[u8], mut i: usize, end: usize) -> usize {
    debug_assert!(end <= b.len());
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        unsafe {
            while i + 16 <= end {
                let v = vld1q_u8(b.as_ptr().add(i));
                let alpha = vcltq_u8(vsubq_u8(vorrq_u8(v, vdupq_n_u8(0x20)), vdupq_n_u8(b'a')), vdupq_n_u8(26));
                let digit = vcltq_u8(vsubq_u8(v, vdupq_n_u8(b'0')), vdupq_n_u8(10));
                let under = vceqq_u8(v, vdupq_n_u8(b'_'));
                let stop = vmvnq_u8(vorrq_u8(vorrq_u8(alpha, digit), under));
                let bits = nibble_mask(stop);
                if bits != 0 {
                    return i + (bits.trailing_zeros() >> 2) as usize;
                }
                i += 16;
            }
        }
    }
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
pub fn skip_ws(b: &[u8], mut i: usize, end: usize) -> usize {
    debug_assert!(end <= b.len());
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        unsafe {
            while i + 16 <= end {
                let v = vld1q_u8(b.as_ptr().add(i));
                let ws = vorrq_u8(vceqq_u8(v, vdupq_n_u8(b' ')), vcltq_u8(vsubq_u8(v, vdupq_n_u8(9)), vdupq_n_u8(5)));
                let bits = nibble_mask(vmvnq_u8(ws));
                if bits != 0 {
                    return i + (bits.trailing_zeros() >> 2) as usize;
                }
                i += 16;
            }
        }
    }
    while i < end {
        if CLASS[unsafe { *b.get_unchecked(i) } as usize] != C_WS {
            return i;
        }
        i += 1;
    }
    end
}
