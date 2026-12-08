pub fn __eris_fmt_spec_push_cp(out: &mut String, cp: u32) {
    if cp < 0x80u32 {
        out.push_byte(cp as u8);
    } else if cp < 0x800u32 {
        out.push_byte((0xC0u32 | (cp >> 6u32)) as u8);
        out.push_byte((0x80u32 | (cp & 0x3Fu32)) as u8);
    } else if cp < 0x10000u32 {
        out.push_byte((0xE0u32 | (cp >> 12u32)) as u8);
        out.push_byte((0x80u32 | ((cp >> 6u32) & 0x3Fu32)) as u8);
        out.push_byte((0x80u32 | (cp & 0x3Fu32)) as u8);
    } else {
        out.push_byte((0xF0u32 | (cp >> 18u32)) as u8);
        out.push_byte((0x80u32 | ((cp >> 12u32) & 0x3Fu32)) as u8);
        out.push_byte((0x80u32 | ((cp >> 6u32) & 0x3Fu32)) as u8);
        out.push_byte((0x80u32 | (cp & 0x3Fu32)) as u8);
    }
}

pub fn __eris_fmt_spec_push_fill(out: &mut String, fill: u32, count: usize) {
    let mut i: usize = 0;
    while i < count {
        __eris_fmt_spec_push_cp(out, fill);
        i += 1;
    }
}

pub fn __eris_fmt_spec_char_count(s: &str) -> usize {
    let b = s.as_bytes();
    let mut n: usize = 0;
    let mut i: usize = 0;
    while i < b.len() {
        if (b[i] & 0xC0u8) != 0x80u8 {
            n += 1;
        }
        i += 1;
    }
    n
}

pub fn __eris_fmt_spec_pad(out: &mut String, s: &str, fill: u32, align: u8, width: usize) {
    let clen = __eris_fmt_spec_char_count(s);
    if clen >= width {
        out.push_str(s);
        return;
    }
    let pad = width - clen;
    if align == 1u8 {
        out.push_str(s);
        __eris_fmt_spec_push_fill(out, fill, pad);
    } else if align == 3u8 {
        let left = pad / 2;
        let right = pad - left;
        __eris_fmt_spec_push_fill(out, fill, left);
        out.push_str(s);
        __eris_fmt_spec_push_fill(out, fill, right);
    } else {
        __eris_fmt_spec_push_fill(out, fill, pad);
        out.push_str(s);
    }
}

pub fn __eris_fmt_spec_str(out: &mut String, s: &str, prec: i64, fill: u32, align: u8, width: usize) {
    let eff_align = if align == 0u8 { 1u8 } else { align };
    if prec >= 0 {
        let max_chars = prec as usize;
        let b = s.as_bytes();
        let mut seen: usize = 0;
        let mut cut: usize = b.len();
        let mut i: usize = 0;
        while i < b.len() {
            if (b[i] & 0xC0u8) != 0x80u8 {
                if seen == max_chars {
                    cut = i;
                    break;
                }
                seen += 1;
            }
            i += 1;
        }
        __eris_fmt_spec_pad(out, &s[0..cut], fill, eff_align, width);
    } else {
        __eris_fmt_spec_pad(out, s, fill, eff_align, width);
    }
}

pub fn __eris_fmt_spec_num_pad(
    out: &mut String,
    prefix: &str,
    body: &str,
    zero_pad: bool,
    fill: u32,
    align: u8,
    width: usize,
) {
    let total = prefix.len() + body.len();
    if zero_pad && align == 0u8 {
        out.push_str(prefix);
        if total < width {
            __eris_fmt_spec_push_fill(out, 48u32, width - total);
        }
        out.push_str(body);
        return;
    }
    let mut tmp = String::with_capacity(total);
    tmp.push_str(prefix);
    tmp.push_str(body);
    let eff_align = if align == 0u8 { 2u8 } else { align };
    __eris_fmt_spec_pad(out, tmp.as_str(), fill, eff_align, width);
}

pub fn __eris_fmt_spec_int(
    out: &mut String,
    val: i64,
    is_unsigned: bool,
    sign_plus: bool,
    zero_pad: bool,
    fill: u32,
    align: u8,
    width: usize,
) {
    let neg = !is_unsigned && val < 0;
    let mut mag: u64 = if neg { 0u64.wrapping_sub(val as u64) } else { val as u64 };
    let mut buf: [u8; 24] = [0u8; 24];
    let mut len: usize = 0;
    if mag == 0u64 {
        buf[0] = 48u8;
        len = 1;
    } else {
        while mag > 0u64 {
            buf[len] = 48u8 + ((mag % 10u64) as u8);
            mag /= 10u64;
            len += 1;
        }
    }
    let mut body = String::with_capacity(len);
    let mut i = len;
    while i > 0 {
        i -= 1;
        body.push_byte(buf[i]);
    }
    let prefix = if neg {
        "-"
    } else if sign_plus {
        "+"
    } else {
        ""
    };
    __eris_fmt_spec_num_pad(out, prefix, body.as_str(), zero_pad, fill, align, width);
}

pub fn __eris_fmt_spec_radix(
    out: &mut String,
    val: u64,
    bits: u32,
    base: u64,
    upper: bool,
    alt: bool,
    zero_pad: bool,
    fill: u32,
    align: u8,
    width: usize,
) {
    let mut v: u64 = if bits == 8u32 {
        val & 0xFFu64
    } else if bits == 32u32 {
        val & 0xFFFF_FFFFu64
    } else {
        val
    };
    let mut buf: [u8; 64] = [0u8; 64];
    let mut len: usize = 0;
    if v == 0u64 {
        buf[0] = 48u8;
        len = 1;
    } else {
        let a_base: u8 = if upper { 65u8 } else { 97u8 };
        while v > 0u64 {
            let d = (v % base) as u8;
            buf[len] = if d < 10u8 { 48u8 + d } else { a_base + (d - 10u8) };
            v /= base;
            len += 1;
        }
    }
    let mut body = String::with_capacity(len);
    let mut i = len;
    while i > 0 {
        i -= 1;
        body.push_byte(buf[i]);
    }
    let prefix = if !alt {
        ""
    } else if base == 16u64 {
        "0x"
    } else if base == 2u64 {
        "0b"
    } else {
        "0o"
    };
    __eris_fmt_spec_num_pad(out, prefix, body.as_str(), zero_pad, fill, align, width);
}

pub fn __eris_fmt_spec_debug_esc_byte(out: &mut String, b: u8, esc_squote: bool, esc_dquote: bool) {
    if b == 0u8 {
        out.push_str("\\0");
    } else if b == 9u8 {
        out.push_str("\\t");
    } else if b == 10u8 {
        out.push_str("\\n");
    } else if b == 13u8 {
        out.push_str("\\r");
    } else if b == 92u8 {
        out.push_str("\\\\");
    } else if b == 39u8 && esc_squote {
        out.push_str("\\'");
    } else if b == 34u8 && esc_dquote {
        out.push_str("\\\"");
    } else if b >= 32u8 && b <= 126u8 {
        out.push_byte(b);
    } else {
        out.push_str("\\u{");
        let mut h = String::new();
        __eris_fmt_spec_radix(&mut h, b as u64, 8u32, 16u64, false, false, false, 32u32, 0u8, 0);
        out.push_str(h.as_str());
        out.push_byte(125u8);
    }
}

pub fn __eris_fmt_spec_debug_char(out: &mut String, c: char) {
    out.push_byte(39u8);
    let cp = c as u32;
    if cp < 128u32 {
        __eris_fmt_spec_debug_esc_byte(out, cp as u8, true, false);
    } else {
        __eris_fmt_spec_push_cp(out, cp);
    }
    out.push_byte(39u8);
}

pub fn __eris_fmt_spec_debug_str(out: &mut String, s: &str) {
    out.push_byte(34u8);
    let b = s.as_bytes();
    let mut i: usize = 0;
    while i < b.len() {
        let ch = b[i];
        if ch < 128u8 {
            __eris_fmt_spec_debug_esc_byte(out, ch, false, true);
        } else {
            out.push_byte(ch);
        }
        i += 1;
    }
    out.push_byte(34u8);
}

pub fn __eris_fmt_spec_f64_debug(out: &mut String, x: f64) {
    let s = __eris_fmt_f64(x);
    let b = s.as_bytes();
    let mut has_dot_or_alpha = false;
    let mut i: usize = 0;
    while i < b.len() {
        if b[i] == 46u8 || b[i] == 78u8 || b[i] == 105u8 {
            has_dot_or_alpha = true;
            break;
        }
        i += 1;
    }
    out.push_str(s.as_str());
    if !has_dot_or_alpha {
        out.push_str(".0");
    }
}

pub fn __eris_fmt_spec_f64_fixed(
    out: &mut String,
    x: f64,
    prec_in: i64,
    sign_plus: bool,
    zero_pad: bool,
    fill: u32,
    align: u8,
    width: usize,
) {
    let bits = x.to_bits();
    let neg = (bits >> 63u64) != 0u64;
    let exp_bits = (bits >> 52u64) & 0x7FFu64;
    let mant = bits & 0x000F_FFFF_FFFF_FFFFu64;
    if exp_bits == 0x7FFu64 {
        if mant != 0u64 {
            __eris_fmt_spec_num_pad(out, "", "NaN", zero_pad, fill, align, width);
            return;
        }
        let sp = if neg {
            "-"
        } else if sign_plus {
            "+"
        } else {
            ""
        };
        __eris_fmt_spec_num_pad(out, sp, "inf", zero_pad, fill, align, width);
        return;
    }
    let prefix = if neg {
        "-"
    } else if sign_plus {
        "+"
    } else {
        ""
    };
    if prec_in < 0 {
        let abs_s = __eris_fmt_f64(x.abs());
        __eris_fmt_spec_num_pad(out, prefix, abs_s.as_str(), zero_pad, fill, align, width);
        return;
    }
    let prec = prec_in as usize;
    let mut body = String::with_capacity(prec + 24);
    if exp_bits == 0u64 && mant == 0u64 {
        body.push_byte(48u8);
        if prec > 0 {
            body.push_byte(46u8);
            __eris_fmt_spec_push_fill(&mut body, 48u32, prec);
        }
        __eris_fmt_spec_num_pad(out, prefix, body.as_str(), zero_pad, fill, align, width);
        return;
    }
    let e = if exp_bits == 0u64 { -1074i64 } else { (exp_bits as i64) - 1075i64 };
    let f = if exp_bits == 0u64 { mant } else { (1u64 << 52u64) | mant };
    let mut r: [u64; 44] = [0u64; 44];
    let mut s: [u64; 44] = [0u64; 44];
    let mut tmp: [u64; 44] = [0u64; 44];
    let mut nr: usize = 0;
    let mut ns: usize = 0;
    if e >= 0 {
        nr = __eris_bi_shl(&mut r, __eris_bi_set(&mut r, f), e as usize);
        ns = __eris_bi_set(&mut s, 1u64);
    } else {
        nr = __eris_bi_set(&mut r, f);
        ns = __eris_bi_shl(&mut s, __eris_bi_set(&mut s, 1u64), (-e) as usize);
    }
    let bl = (63u32 - f.leading_zeros()) as i64;
    let mut k = ((e + bl) * 78913i64) >> 18i64;
    if k < 0 {
        let ku = (-k) as usize;
        nr = __eris_bi_shl(&mut r, __eris_bi_mul_pow5(&mut r, nr, ku), ku);
    } else if k > 0 {
        let ku = k as usize;
        ns = __eris_bi_shl(&mut s, __eris_bi_mul_pow5(&mut s, ns, ku), ku);
    }
    while __eris_bi_cmp(&r, nr, &s, ns) >= 0 {
        ns = __eris_bi_mul_u32(&mut s, ns, 10u64);
        k += 1;
    }
    loop {
        __eris_bi_copy(&mut tmp, &r, nr);
        let nt = __eris_bi_mul_u32(&mut tmp, nr, 10u64);
        if __eris_bi_cmp(&tmp, nt, &s, ns) < 0 {
            nr = __eris_bi_mul_u32(&mut r, nr, 10u64);
            k -= 1;
        } else {
            break;
        }
    }
    let need = k + (prec as i64);
    if need < 0 {
        body.push_byte(48u8);
        if prec > 0 {
            body.push_byte(46u8);
            __eris_fmt_spec_push_fill(&mut body, 48u32, prec);
        }
        __eris_fmt_spec_num_pad(out, prefix, body.as_str(), zero_pad, fill, align, width);
        return;
    }
    if need == 0 {
        __eris_bi_copy(&mut tmp, &r, nr);
        let nt2 = __eris_bi_shl(&mut tmp, nr, 1);
        let up = __eris_bi_cmp(&tmp, nt2, &s, ns) > 0;
        if prec == 0 {
            body.push_byte(if up { 49u8 } else { 48u8 });
        } else {
            body.push_byte(48u8);
            body.push_byte(46u8);
            __eris_fmt_spec_push_fill(&mut body, 48u32, prec - 1);
            body.push_byte(if up { 49u8 } else { 48u8 });
        }
        __eris_fmt_spec_num_pad(out, prefix, body.as_str(), zero_pad, fill, align, width);
        return;
    }
    let mut need_u = need as usize;
    if need_u > 380 {
        need_u = 380;
    }
    let mut digs: [u8; 384] = [0u8; 384];
    let mut idx: usize = 0;
    while idx < need_u {
        nr = __eris_bi_mul_u32(&mut r, nr, 10u64);
        let mut d: u8 = 0;
        while __eris_bi_cmp(&r, nr, &s, ns) >= 0 {
            nr = __eris_bi_sub(&mut r, nr, &s, ns);
            d += 1;
        }
        digs[idx] = d;
        idx += 1;
    }
    __eris_bi_copy(&mut tmp, &r, nr);
    let nt2 = __eris_bi_shl(&mut tmp, nr, 1);
    let cm = __eris_bi_cmp(&tmp, nt2, &s, ns);
    let round_up = cm > 0 || (cm == 0 && (digs[need_u - 1] & 1u8) != 0u8);
    let mut carry_out = false;
    if round_up {
        let mut ci = need_u;
        carry_out = true;
        while ci > 0 && carry_out {
            ci -= 1;
            if digs[ci] < 9u8 {
                digs[ci] += 1u8;
                carry_out = false;
            } else {
                digs[ci] = 0u8;
            }
        }
        if carry_out {
            k += 1;
        }
    }
    let total_d = if carry_out { need_u + 1 } else { need_u };
    if k <= 0 {
        body.push_byte(48u8);
        if prec > 0 {
            body.push_byte(46u8);
            let mut z: i64 = 0;
            let nz = -k;
            while z < nz {
                body.push_byte(48u8);
                z += 1;
            }
            let mut j: usize = 0;
            while j < total_d {
                let d = if carry_out {
                    if j == 0 { 1u8 } else { digs[j - 1] }
                } else {
                    digs[j]
                };
                body.push_byte(48u8 + d);
                j += 1;
            }
        }
    } else {
        let ku = k as usize;
        let mut j: usize = 0;
        while j < ku {
            let d = if j < total_d {
                if carry_out {
                    if j == 0 { 1u8 } else { digs[j - 1] }
                } else {
                    digs[j]
                }
            } else {
                0u8
            };
            body.push_byte(48u8 + d);
            j += 1;
        }
        if prec > 0 {
            body.push_byte(46u8);
            let mut f_idx: usize = 0;
            while f_idx < prec {
                let pos = ku + f_idx;
                let d = if pos < total_d {
                    if carry_out {
                        if pos == 0 { 1u8 } else { digs[pos - 1] }
                    } else {
                        digs[pos]
                    }
                } else {
                    0u8
                };
                body.push_byte(48u8 + d);
                f_idx += 1;
            }
        }
    }
    __eris_fmt_spec_num_pad(out, prefix, body.as_str(), zero_pad, fill, align, width);
}

pub fn __eris_fmt_spec_push_i64_raw(out: &mut String, v: i64) {
    let mut mag: u64 = if v < 0 {
        out.push_byte(45u8);
        (0u64).wrapping_sub(v as u64)
    } else {
        v as u64
    };
    if mag == 0u64 {
        out.push_byte(48u8);
        return;
    }
    let mut buf: [u8; 24] = [0u8; 24];
    let mut n: usize = 0;
    while mag > 0u64 {
        buf[n] = 48u8 + ((mag % 10u64) as u8);
        mag /= 10u64;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        out.push_byte(buf[n]);
    }
}

pub fn __eris_fmt_spec_f64_exp(
    out: &mut String,
    x: f64,
    prec_in: i64,
    upper: bool,
    sign_plus: bool,
    zero_pad: bool,
    fill: u32,
    align: u8,
    width: usize,
) {
    let bits = x.to_bits();
    let neg = (bits >> 63u64) != 0u64;
    let exp_bits = (bits >> 52u64) & 0x7FFu64;
    let mant = bits & 0x000F_FFFF_FFFF_FFFFu64;
    if exp_bits == 0x7FFu64 {
        if mant != 0u64 {
            __eris_fmt_spec_num_pad(out, "", "NaN", zero_pad, fill, align, width);
            return;
        }
        let sp = if neg {
            "-"
        } else if sign_plus {
            "+"
        } else {
            ""
        };
        __eris_fmt_spec_num_pad(out, sp, "inf", zero_pad, fill, align, width);
        return;
    }
    let prefix = if neg {
        "-"
    } else if sign_plus {
        "+"
    } else {
        ""
    };
    let e_ch: u8 = if upper { 69u8 } else { 101u8 };
    let mut body = String::with_capacity(if prec_in > 0 { (prec_in as usize) + 16 } else { 32 });
    if exp_bits == 0u64 && mant == 0u64 {
        body.push_byte(48u8);
        if prec_in > 0 {
            body.push_byte(46u8);
            __eris_fmt_spec_push_fill(&mut body, 48u32, prec_in as usize);
        }
        body.push_byte(e_ch);
        body.push_byte(48u8);
        __eris_fmt_spec_num_pad(out, prefix, body.as_str(), zero_pad, fill, align, width);
        return;
    }
    let e = if exp_bits == 0u64 { -1074i64 } else { (exp_bits as i64) - 1075i64 };
    let f = if exp_bits == 0u64 { mant } else { (1u64 << 52u64) | mant };
    if prec_in < 0 {
        let unequal = exp_bits > 1u64 && mant == 0u64;
        let mut digits: [u8; 24] = [0u8; 24];
        let (nd, k) = __eris_dragon4_digits(f, e, unequal, &mut digits);
        body.push_byte(digits[0]);
        if nd > 1 {
            body.push_byte(46u8);
            let mut i: usize = 1;
            while i < nd {
                body.push_byte(digits[i]);
                i += 1;
            }
        }
        body.push_byte(e_ch);
        __eris_fmt_spec_push_i64_raw(&mut body, k - 1i64);
        __eris_fmt_spec_num_pad(out, prefix, body.as_str(), zero_pad, fill, align, width);
        return;
    }
    let prec = prec_in as usize;
    let mut r: [u64; 44] = [0u64; 44];
    let mut s: [u64; 44] = [0u64; 44];
    let mut tmp: [u64; 44] = [0u64; 44];
    let mut nr: usize = 0;
    let mut ns: usize = 0;
    if e >= 0 {
        nr = __eris_bi_shl(&mut r, __eris_bi_set(&mut r, f), e as usize);
        ns = __eris_bi_set(&mut s, 1u64);
    } else {
        nr = __eris_bi_set(&mut r, f);
        ns = __eris_bi_shl(&mut s, __eris_bi_set(&mut s, 1u64), (-e) as usize);
    }
    let bl = (63u32 - f.leading_zeros()) as i64;
    let mut k = ((e + bl) * 78913i64) >> 18i64;
    if k < 0 {
        let ku = (-k) as usize;
        nr = __eris_bi_shl(&mut r, __eris_bi_mul_pow5(&mut r, nr, ku), ku);
    } else if k > 0 {
        let ku = k as usize;
        ns = __eris_bi_shl(&mut s, __eris_bi_mul_pow5(&mut s, ns, ku), ku);
    }
    while __eris_bi_cmp(&r, nr, &s, ns) >= 0 {
        ns = __eris_bi_mul_u32(&mut s, ns, 10u64);
        k += 1;
    }
    loop {
        __eris_bi_copy(&mut tmp, &r, nr);
        let nt = __eris_bi_mul_u32(&mut tmp, nr, 10u64);
        if __eris_bi_cmp(&tmp, nt, &s, ns) < 0 {
            nr = __eris_bi_mul_u32(&mut r, nr, 10u64);
            k -= 1;
        } else {
            break;
        }
    }
    let mut need_u = prec + 1;
    if need_u > 380 {
        need_u = 380;
    }
    let mut digs: [u8; 384] = [0u8; 384];
    let mut idx: usize = 0;
    while idx < need_u {
        nr = __eris_bi_mul_u32(&mut r, nr, 10u64);
        let mut d: u8 = 0;
        while __eris_bi_cmp(&r, nr, &s, ns) >= 0 {
            nr = __eris_bi_sub(&mut r, nr, &s, ns);
            d += 1;
        }
        digs[idx] = d;
        idx += 1;
    }
    __eris_bi_copy(&mut tmp, &r, nr);
    let nt2 = __eris_bi_shl(&mut tmp, nr, 1);
    let cm = __eris_bi_cmp(&tmp, nt2, &s, ns);
    let round_up = cm > 0 || (cm == 0 && (digs[need_u - 1] & 1u8) != 0u8);
    let mut carry_out = false;
    if round_up {
        let mut ci = need_u;
        carry_out = true;
        while ci > 0 && carry_out {
            ci -= 1;
            if digs[ci] < 9u8 {
                digs[ci] += 1u8;
                carry_out = false;
            } else {
                digs[ci] = 0u8;
            }
        }
        if carry_out {
            k += 1;
        }
    }
    if carry_out {
        body.push_byte(49u8);
        if prec > 0 {
            body.push_byte(46u8);
            __eris_fmt_spec_push_fill(&mut body, 48u32, prec);
        }
    } else {
        body.push_byte(48u8 + digs[0]);
        if prec > 0 {
            body.push_byte(46u8);
            let mut j: usize = 1;
            while j <= prec {
                body.push_byte(if j < need_u { 48u8 + digs[j] } else { 48u8 });
                j += 1;
            }
        }
    }
    body.push_byte(e_ch);
    __eris_fmt_spec_push_i64_raw(&mut body, k - 1i64);
    __eris_fmt_spec_num_pad(out, prefix, body.as_str(), zero_pad, fill, align, width);
}
