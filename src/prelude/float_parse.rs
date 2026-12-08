pub fn __eris_bi_divmod_u64(rem: &mut [u64], n_rem_in: usize, den: &[u64], n_den: usize) -> (u64, usize) {
    let mut n_rem = n_rem_in;
    if __eris_bi_cmp(rem, n_rem, den, n_den) < 0 {
        return (0u64, n_rem);
    }
    let k = __eris_bi_bitlen(rem, n_rem) - __eris_bi_bitlen(den, n_den);
    let mut d_sh: [u64; 44] = [0u64; 44];
    __eris_bi_copy(&mut d_sh, den, n_den);
    let mut nd = __eris_bi_shl(&mut d_sh, n_den, k);
    let mut q: u64 = 0;
    let mut step: usize = 0;
    while step <= k {
        q <<= 1u64;
        if __eris_bi_cmp(rem, n_rem, &d_sh, nd) >= 0 {
            n_rem = __eris_bi_sub(rem, n_rem, &d_sh, nd);
            q |= 1u64;
        }
        if step < k {
            nd = __eris_bi_shr1(&mut d_sh, nd);
        }
        step += 1;
    }
    (q, n_rem)
}

pub fn __eris_parse_f64_bigint(sig: u64, exp10: i64, sticky: bool, neg: bool) -> f64 {
    let sign_bit: u64 = if neg { 1u64 << 63u64 } else { 0u64 };
    let mut num: [u64; 44] = [0u64; 44];
    let mut den: [u64; 44] = [0u64; 44];
    let mut tmp: [u64; 44] = [0u64; 44];
    let mut nn = __eris_bi_set(&mut num, sig);
    let mut e = exp10;
    if sticky {
        nn = __eris_bi_mul_u32(&mut num, nn, 10u64);
        let one: [u64; 1] = [1u64];
        nn = __eris_bi_add_into(&mut tmp, &num, nn, &one, 1);
        __eris_bi_copy(&mut num, &tmp, nn);
        e -= 1;
    }
    let mut nd = __eris_bi_set(&mut den, 1u64);
    if e >= 0 {
        let eu = e as usize;
        nn = __eris_bi_shl(&mut num, __eris_bi_mul_pow5(&mut num, nn, eu), eu);
    } else {
        let eu = (-e) as usize;
        nd = __eris_bi_shl(&mut den, __eris_bi_mul_pow5(&mut den, nd, eu), eu);
    }
    let mut exp2 = (__eris_bi_bitlen(&num, nn) as i64) - (__eris_bi_bitlen(&den, nd) as i64);
    if exp2 >= 0 {
        __eris_bi_copy(&mut tmp, &den, nd);
        let nt = __eris_bi_shl(&mut tmp, nd, exp2 as usize);
        if __eris_bi_cmp(&num, nn, &tmp, nt) < 0 {
            exp2 -= 1;
        }
    } else {
        __eris_bi_copy(&mut tmp, &num, nn);
        let nt = __eris_bi_shl(&mut tmp, nn, (-exp2) as usize);
        if __eris_bi_cmp(&tmp, nt, &den, nd) < 0 {
            exp2 -= 1;
        }
    }
    let shift = if exp2 < -1022 { -1074i64 } else { exp2 - 52i64 };
    if shift >= 0 {
        nd = __eris_bi_shl(&mut den, nd, shift as usize);
    } else {
        nn = __eris_bi_shl(&mut num, nn, (-shift) as usize);
    }
    let (mut q, nr) = __eris_bi_divmod_u64(&mut num, nn, &den, nd);
    let nr2 = __eris_bi_shl(&mut num, nr, 1);
    let cm = __eris_bi_cmp(&num, nr2, &den, nd);
    if cm > 0 || (cm == 0 && (q & 1u64) == 1u64) {
        q += 1u64;
        if shift != -1074 && q == (1u64 << 53u64) {
            q >>= 1u64;
            exp2 += 1;
        }
    }
    let bits = if exp2 < -1022 {
        if q >= (1u64 << 52u64) {
            sign_bit | (1u64 << 52u64) | (q & 0x000F_FFFF_FFFF_FFFFu64)
        } else {
            sign_bit | q
        }
    } else {
        let bexp = (exp2 + 1023i64) as u64;
        if bexp >= 0x7FFu64 {
            sign_bit | (0x7FFu64 << 52u64)
        } else {
            sign_bit | (bexp << 52u64) | (q & 0x000F_FFFF_FFFF_FFFFu64)
        }
    };
    f64::from_bits(bits)
}

pub fn __eris_parse_f64_str(s: &str) -> Result<f64, i64> {
    let bs = s.as_bytes();
    let n = bs.len();
    if n == 0 {
        return Result::<f64, i64>::Err(1);
    }
    let mut i: usize = 0;
    let mut neg = false;
    if bs[i] == 45u8 {
        neg = true;
        i += 1;
    } else if bs[i] == 43u8 {
        i += 1;
    }
    if i >= n {
        return Result::<f64, i64>::Err(1);
    }
    let rem = n - i;
    let sign_bit: u64 = if neg { 1u64 << 63u64 } else { 0u64 };
    if rem == 3 {
        let c0 = bs[i] | 32u8;
        let c1 = bs[i + 1] | 32u8;
        let c2 = bs[i + 2] | 32u8;
        if c0 == 105u8 && c1 == 110u8 && c2 == 102u8 {
            return Result::<f64, i64>::Ok(f64::from_bits(sign_bit | (0x7FFu64 << 52u64)));
        }
        if c0 == 110u8 && c1 == 97u8 && c2 == 110u8 {
            return Result::<f64, i64>::Ok(f64::from_bits(sign_bit | (0x7FFu64 << 52u64) | (1u64 << 51u64)));
        }
    }
    if rem == 8
        && (bs[i] | 32u8) == 105u8
        && (bs[i + 1] | 32u8) == 110u8
        && (bs[i + 2] | 32u8) == 102u8
        && (bs[i + 3] | 32u8) == 105u8
        && (bs[i + 4] | 32u8) == 110u8
        && (bs[i + 5] | 32u8) == 105u8
        && (bs[i + 6] | 32u8) == 116u8
        && (bs[i + 7] | 32u8) == 121u8
    {
        return Result::<f64, i64>::Ok(f64::from_bits(sign_bit | (0x7FFu64 << 52u64)));
    }
    let mut sig: u64 = 0;
    let mut ndig: i64 = 0;
    let mut has_digit = false;
    let mut has_dot = false;
    let mut exp10: i64 = 0;
    let mut sticky = false;
    while i < n {
        let c = bs[i];
        if c >= 48u8 && c <= 57u8 {
            has_digit = true;
            let d = (c - 48u8) as u64;
            if ndig == 0 && d == 0u64 {
                if has_dot {
                    exp10 -= 1;
                }
            } else if ndig < 19 {
                sig = sig * 10u64 + d;
                ndig += 1;
                if has_dot {
                    exp10 -= 1;
                }
            } else {
                if d != 0u64 {
                    sticky = true;
                }
                if !has_dot {
                    exp10 += 1;
                }
            }
            i += 1;
        } else if c == 46u8 && !has_dot {
            has_dot = true;
            i += 1;
        } else {
            break;
        }
    }
    if !has_digit {
        return Result::<f64, i64>::Err(1);
    }
    if i < n && (bs[i] == 101u8 || bs[i] == 69u8) {
        i += 1;
        let mut eneg = false;
        if i < n && bs[i] == 45u8 {
            eneg = true;
            i += 1;
        } else if i < n && bs[i] == 43u8 {
            i += 1;
        }
        let mut ehas = false;
        let mut ev: i64 = 0;
        while i < n && bs[i] >= 48u8 && bs[i] <= 57u8 {
            ehas = true;
            if ev < 100000 {
                ev = ev * 10 + ((bs[i] - 48u8) as i64);
            }
            i += 1;
        }
        if !ehas {
            return Result::<f64, i64>::Err(1);
        }
        exp10 += if eneg { -ev } else { ev };
    }
    if i != n {
        return Result::<f64, i64>::Err(1);
    }
    if sig == 0u64 {
        return Result::<f64, i64>::Ok(f64::from_bits(sign_bit));
    }
    if sig < (1u64 << 53u64) && !sticky && exp10 >= -22 && exp10 <= 22 {
        let mut p: f64 = 1.0;
        let mut ae = if exp10 < 0 { -exp10 } else { exp10 };
        while ae > 0 {
            p = p * 10.0;
            ae -= 1;
        }
        let v = if exp10 >= 0 { (sig as f64) * p } else { (sig as f64) / p };
        return Result::<f64, i64>::Ok(if neg { -v } else { v });
    }
    if exp10 + ndig > 312 {
        return Result::<f64, i64>::Ok(f64::from_bits(sign_bit | (0x7FFu64 << 52u64)));
    }
    if exp10 + ndig < -330 {
        return Result::<f64, i64>::Ok(f64::from_bits(sign_bit));
    }
    Result::<f64, i64>::Ok(__eris_parse_f64_bigint(sig, exp10, sticky, neg))
}
