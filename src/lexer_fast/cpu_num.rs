//! Pure-integer 128-bit exact decimal->IEEE-754 f64 converter, numeric & char literal CPU scanners.

use super::cpu_ref::{is_digit, is_ident_cont};
use crate::bytecode::*;

const LEX_POW5_POS_HI: [u64; 9] = [
    0xa000_0000_0000_0000,
    0xc800_0000_0000_0000,
    0x9c40_0000_0000_0000,
    0xbebc_2000_0000_0000,
    0x8e1b_c9bf_0400_0000,
    0x9dc5_ada8_2b70_b59d,
    0xc278_1f49_ffcf_a6d5,
    0x93ba_47c9_80e9_8cdf,
    0xaa7e_ebfb_9df9_de8d,
];
const LEX_POW5_POS_LO: [u64; 9] = [
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0000,
    0xf020_0000_0000_0000,
    0x3cbf_6b71_c76b_25fb,
    0xc66f_336c_36b1_0137,
    0xddbb_901b_98fe_eab8,
];
const LEX_POW5_POS_E: [i32; 9] = [2, 4, 9, 18, 37, 74, 148, 297, 594];

const LEX_POW5_NEG_HI: [u64; 9] = [
    0xcccc_cccc_cccc_cccc,
    0xa3d7_0a3d_70a3_d70a,
    0xd1b7_1758_e219_652b,
    0xabcc_7711_8461_cefc,
    0xe695_94be_c44d_e15b,
    0xcfb1_1ead_4539_94ba,
    0xa87f_ea27_a539_e9a5,
    0xddd0_467c_64bc_e4a0,
    0xc031_4325_637a_1939,
];
const LEX_POW5_NEG_LO: [u64; 9] = [
    0xcccc_cccc_cccc_cccd,
    0x3d70_a3d7_0a3d_70a4,
    0xd3c3_6113_404e_a4a9,
    0xfdc2_0d2b_36ba_7c3d,
    0x4c2e_be68_7989_a9b4,
    0x67de_18ed_a581_4af2,
    0x3f23_98d7_47b3_6224,
    0xac7c_b3f6_d05d_dbdf,
    0xfa91_1155_fefb_5309,
];
const LEX_POW5_NEG_E: [i32; 9] = [-3, -5, -10, -19, -38, -75, -149, -298, -595];

#[inline]
fn mulhi_u64(a: u64, b: u64) -> u64 {
    (((a as u128) * (b as u128)) >> 64) as u64
}

#[inline]
fn lex_mul128_norm_cpu(a_hi: &mut u64, a_lo: &mut u64, a_e: &mut i32, b_hi: u64, b_lo: u64, b_e: i32) {
    let mut hh = mulhi_u64(*a_hi, b_hi);
    let hl = a_hi.wrapping_mul(b_hi);
    let m1 = mulhi_u64(*a_hi, b_lo);
    let m2 = mulhi_u64(*a_lo, b_hi);
    let s1 = hl.wrapping_add(m1);
    let c1 = u64::from(s1 < hl);
    let mut s2 = s1.wrapping_add(m2);
    let c2 = u64::from(s2 < s1);
    hh = hh.wrapping_add(c1).wrapping_add(c2);
    let mut e = *a_e + b_e + 1;
    if (hh >> 63) == 0 {
        hh = (hh << 1) | (s2 >> 63);
        s2 <<= 1;
        e -= 1;
    }
    *a_hi = hh;
    *a_lo = s2;
    *a_e = e;
}

/// Pure-integer 128-bit exact decimal -> IEEE-754 `f64` bits converter (1:1 mirror of `lexer.metal`).
pub fn lex_dec_to_f64_bits_cpu(mut mant: u64, exp10: i32) -> u64 {
    if mant == 0 {
        return 0;
    }
    if exp10 > 309 {
        return 0x7FF0_0000_0000_0000;
    }
    if exp10 < -342 {
        return 0;
    }
    let mut pow5_exp = exp10;
    let bin_exp = exp10;
    for _ in 0..28 {
        if pow5_exp >= 0 || (mant % 5) != 0 {
            break;
        }
        mant /= 5;
        pow5_exp += 1;
    }

    let lz = mant.leading_zeros();
    let m_hi = mant << lz;
    let m_e = 63 - (lz as i32) + bin_exp;

    let mut acc_hi = 1u64 << 63;
    let mut acc_lo = 0u64;
    let mut acc_e = 0i32;
    if pow5_exp > 0 {
        let q = pow5_exp as u32;
        for bit in 0..9usize {
            if ((q >> bit) & 1) != 0 {
                lex_mul128_norm_cpu(
                    &mut acc_hi,
                    &mut acc_lo,
                    &mut acc_e,
                    LEX_POW5_POS_HI[bit],
                    LEX_POW5_POS_LO[bit],
                    LEX_POW5_POS_E[bit],
                );
            }
        }
    } else if pow5_exp < 0 {
        let q = (-pow5_exp) as u32;
        for bit in 0..9usize {
            if ((q >> bit) & 1) != 0 {
                lex_mul128_norm_cpu(
                    &mut acc_hi,
                    &mut acc_lo,
                    &mut acc_e,
                    LEX_POW5_NEG_HI[bit],
                    LEX_POW5_NEG_LO[bit],
                    LEX_POW5_NEG_E[bit],
                );
            }
        }
    }

    let mut res_hi = m_hi;
    let mut res_lo = 0u64;
    let mut res_e = m_e;
    lex_mul128_norm_cpu(&mut res_hi, &mut res_lo, &mut res_e, acc_hi, acc_lo, acc_e);

    let mut ieee_exp = res_e + 1023;
    if ieee_exp >= 2047 {
        return 0x7FF0_0000_0000_0000;
    }
    if ieee_exp <= 0 {
        let shift = 1 - ieee_exp;
        if shift > 53 {
            return 0;
        }
        let total_shift = (11 + shift) as u32;
        let (mut sig, rem, half) = if total_shift == 64 {
            (0u64, res_hi, 1u64 << 63)
        } else {
            (res_hi >> total_shift, res_hi & ((1u64 << total_shift) - 1), 1u64 << (total_shift - 1))
        };
        if rem > half || (rem == half && (res_lo != 0 || (sig & 1) != 0)) {
            sig += 1;
        }
        return sig;
    }

    let mut sig = res_hi >> 11;
    let rem = res_hi & 0x7FF;
    if rem > 0x400 || (rem == 0x400 && (res_lo != 0 || (sig & 1) != 0)) {
        sig += 1;
        if sig == (1u64 << 53) {
            sig >>= 1;
            ieee_exp += 1;
            if ieee_exp >= 2047 {
                return 0x7FF0_0000_0000_0000;
            }
        }
    }
    ((ieee_exp as u64) << 52) | (sig & ((1u64 << 52) - 1))
}

#[allow(dead_code)]
#[inline]
pub(super) fn scan_num_end_cpu(src: &[u8], p: usize) -> usize {
    let n = src.len();
    let c0 = src[p];
    let mut q = p + 1;
    if c0 == b'0' && q < n {
        let c1 = src[q];
        if matches!(c1, b'x' | b'X' | b'b' | b'B' | b'o' | b'O') {
            q += 1;
            while q < n && is_ident_cont(src[q]) {
                q += 1;
            }
            return q;
        }
    }
    while q < n && (is_digit(src[q]) || src[q] == b'_') {
        q += 1;
    }
    let after_single_dot = p > 0 && src[p - 1] == b'.' && !(p >= 2 && src[p - 2] == b'.');
    if !after_single_dot && q + 1 < n && src[q] == b'.' && is_digit(src[q + 1]) {
        q += 2;
        while q < n && (is_digit(src[q]) || src[q] == b'_') {
            q += 1;
        }
    }
    if q < n && (src[q] == b'e' || src[q] == b'E') {
        let mut epos = q + 1;
        if epos < n && (src[epos] == b'+' || src[epos] == b'-') {
            epos += 1;
        }
        if epos < n && is_digit(src[epos]) {
            q = epos + 1;
            while q < n && (is_digit(src[q]) || src[q] == b'_') {
                q += 1;
            }
        }
    }
    while q < n && is_ident_cont(src[q]) {
        q += 1;
    }
    q
}

#[inline]
pub(super) fn lex_classify_int_suffix_cpu(src: &[u8], s: usize, end: usize) -> u32 {
    match &src[s..end] {
        b"u8" => TOK_INT_U8,
        b"u64" | b"usize" => TOK_INT_U64,
        b"u32" => TOK_INT_U32,
        b"i32" => TOK_INT_I32,
        _ => TOK_INT,
    }
}

#[inline]
pub(super) fn scan_and_parse_num_cpu(src: &[u8], p: usize) -> (usize, u32, u64) {
    let n = src.len();
    let c0 = src[p];
    let mut q = p + 1;
    if c0 == b'0' && q < n {
        let base: u64 = match src[q] {
            b'x' | b'X' => 16,
            b'b' | b'B' => 2,
            b'o' | b'O' => 8,
            _ => 0,
        };
        if base != 0 {
            q += 1;
            let mut val: u64 = 0;
            let mut parsing = true;
            let mut suf_start = usize::MAX;
            while q < n && is_ident_cont(src[q]) {
                let cq = src[q];
                if parsing && cq != b'_' {
                    let d = if is_digit(cq) {
                        (cq - b'0') as u64
                    } else if base == 16 && (b'a'..=b'f').contains(&cq) {
                        (cq - b'a') as u64 + 10
                    } else if base == 16 && (b'A'..=b'F').contains(&cq) {
                        (cq - b'A') as u64 + 10
                    } else {
                        99
                    };
                    if d < base {
                        val = val.wrapping_mul(base).wrapping_add(d);
                    } else {
                        parsing = false;
                        suf_start = q;
                    }
                }
                q += 1;
            }
            let kind = if suf_start != usize::MAX { lex_classify_int_suffix_cpu(src, suf_start, q) } else { TOK_INT };
            return (q, kind, val);
        }
    }

    let mut int_val = (c0 - b'0') as u64;
    let mut mant = (c0 - b'0') as u64;
    let mut sig_digits: u32 = if c0 != b'0' { 1 } else { 0 };
    let mut exp10: i32 = 0;

    while q < n {
        let cq = src[q];
        if is_digit(cq) {
            let d = (cq - b'0') as u64;
            int_val = int_val.wrapping_mul(10).wrapping_add(d);
            if sig_digits > 0 || d != 0 {
                if sig_digits < 19 {
                    mant = mant * 10 + d;
                    sig_digits += 1;
                } else {
                    exp10 += 1;
                }
            }
            q += 1;
        } else if cq == b'_' {
            q += 1;
        } else {
            break;
        }
    }

    let mut is_float = false;
    let after_single_dot = p > 0 && src[p - 1] == b'.' && !(p >= 2 && src[p - 2] == b'.');
    if !after_single_dot && q + 1 < n && src[q] == b'.' && is_digit(src[q + 1]) {
        is_float = true;
        q += 1;
        while q < n {
            let cq = src[q];
            if is_digit(cq) {
                let d = (cq - b'0') as u64;
                if sig_digits == 0 && d == 0 {
                    exp10 -= 1;
                } else if sig_digits < 19 {
                    mant = mant * 10 + d;
                    sig_digits += 1;
                    exp10 -= 1;
                }
                q += 1;
            } else if cq == b'_' {
                q += 1;
            } else {
                break;
            }
        }
    }

    if q < n && (src[q] == b'e' || src[q] == b'E') {
        let mut epos = q + 1;
        let mut neg_exp = false;
        if epos < n && (src[epos] == b'+' || src[epos] == b'-') {
            neg_exp = src[epos] == b'-';
            epos += 1;
        }
        if epos < n && is_digit(src[epos]) {
            is_float = true;
            let mut eacc: i32 = 0;
            q = epos;
            while q < n {
                let cq = src[q];
                if is_digit(cq) {
                    if eacc < 10000 {
                        eacc = eacc * 10 + (cq - b'0') as i32;
                    }
                    q += 1;
                } else if cq == b'_' {
                    q += 1;
                } else {
                    break;
                }
            }
            exp10 += if neg_exp { -eacc } else { eacc };
        }
    }

    let suf_start = q;
    while q < n && is_ident_cont(src[q]) {
        q += 1;
    }
    if !is_float && q > suf_start && src[suf_start] == b'f' && (q - suf_start) == 3 {
        if (src[suf_start + 1] == b'6' && src[suf_start + 2] == b'4')
            || (src[suf_start + 1] == b'3' && src[suf_start + 2] == b'2')
        {
            is_float = true;
        }
    }

    if is_float {
        (q, TOK_FLOAT, lex_dec_to_f64_bits_cpu(mant, exp10))
    } else {
        let kind = if q > suf_start { lex_classify_int_suffix_cpu(src, suf_start, q) } else { TOK_INT };
        (q, kind, int_val)
    }
}

#[inline]
pub(super) fn lex_hex_nibble_cpu(c: u8) -> i32 {
    match c {
        b'0'..=b'9' => (c - b'0') as i32,
        b'a'..=b'f' => (c - b'a') as i32 + 10,
        b'A'..=b'F' => (c - b'A') as i32 + 10,
        _ => -1,
    }
}

#[inline]
pub(super) fn decode_escape_cpu(e: u8) -> u32 {
    match e {
        b'n' => 10,
        b'r' => 13,
        b't' => 9,
        b'0' => 0,
        b'\\' => 92,
        b'\'' => 39,
        b'"' => 34,
        other => other as u32,
    }
}

#[inline]
pub(super) fn match_char_len_cpu(src: &[u8], p: usize) -> usize {
    let n = src.len();
    if p + 2 >= n {
        return 1;
    }
    let c1 = src[p + 1];
    if c1 == b'\\' {
        if p + 3 < n && src[p + 3] == b'\'' {
            return 4;
        }
        if p + 5 < n
            && src[p + 2] == b'x'
            && lex_hex_nibble_cpu(src[p + 3]) >= 0
            && lex_hex_nibble_cpu(src[p + 4]) >= 0
            && src[p + 5] == b'\''
        {
            return 6;
        }
        if p + 6 < n && src[p + 2] == b'u' && src[p + 3] == b'{' {
            let mut q = p + 4;
            let mut digits = 0usize;
            while q < n && digits < 6 && lex_hex_nibble_cpu(src[q]) >= 0 {
                q += 1;
                digits += 1;
            }
            if digits >= 1 && q + 1 < n && src[q] == b'}' && src[q + 1] == b'\'' {
                return (q + 2) - p;
            }
        }
        return 1;
    }
    if c1 < 0x80 {
        if c1 != b'\'' && src[p + 2] == b'\'' {
            return 3;
        }
        return 1;
    }
    if (c1 & 0xE0) == 0xC0 && p + 3 < n && (src[p + 2] & 0xC0) == 0x80 && src[p + 3] == b'\'' {
        return 4;
    }
    if (c1 & 0xF0) == 0xE0
        && p + 4 < n
        && (src[p + 2] & 0xC0) == 0x80
        && (src[p + 3] & 0xC0) == 0x80
        && src[p + 4] == b'\''
    {
        return 5;
    }
    if (c1 & 0xF8) == 0xF0
        && p + 5 < n
        && (src[p + 2] & 0xC0) == 0x80
        && (src[p + 3] & 0xC0) == 0x80
        && (src[p + 4] & 0xC0) == 0x80
        && src[p + 5] == b'\''
    {
        return 6;
    }
    1
}

#[inline]
pub(super) fn decode_char_lit_cpu(src: &[u8], p: usize, clen: usize) -> u32 {
    let c1 = src[p + 1];
    if c1 == b'\\' {
        if clen == 4 {
            return decode_escape_cpu(src[p + 2]);
        }
        if clen == 6 && src[p + 2] == b'x' {
            return ((lex_hex_nibble_cpu(src[p + 3]) as u32) << 4) | (lex_hex_nibble_cpu(src[p + 4]) as u32);
        }
        let mut cp = 0u32;
        for q in (p + 4)..(p + clen - 2) {
            cp = (cp << 4) | (lex_hex_nibble_cpu(src[q]) as u32);
        }
        return cp;
    }
    if clen == 3 {
        return c1 as u32;
    }
    if clen == 4 {
        return (((c1 as u32) & 0x1F) << 6) | ((src[p + 2] as u32) & 0x3F);
    }
    if clen == 5 {
        return (((c1 as u32) & 0x0F) << 12) | (((src[p + 2] as u32) & 0x3F) << 6) | ((src[p + 3] as u32) & 0x3F);
    }
    (((c1 as u32) & 0x07) << 18)
        | (((src[p + 2] as u32) & 0x3F) << 12)
        | (((src[p + 3] as u32) & 0x3F) << 6)
        | ((src[p + 4] as u32) & 0x3F)
}
