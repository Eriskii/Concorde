pub fn __eris_dragon4_digits(f: u64, e: i64, unequal: bool, digits: &mut [u8]) -> (usize, i64) {
    let even = (f & 1u64) == 0u64;
    let mut r: [u64; 44] = [0u64; 44];
    let mut s: [u64; 44] = [0u64; 44];
    let mut mp: [u64; 44] = [0u64; 44];
    let mut mm: [u64; 44] = [0u64; 44];
    let mut tmp: [u64; 44] = [0u64; 44];
    let mut nr: usize = 0;
    let mut ns: usize = 0;
    let mut nmp: usize = 0;
    let mut nmm: usize = 0;
    let sh_u: usize = if unequal { 1 } else { 0 };
    if e >= 0 {
        let eu = e as usize;
        nr = __eris_bi_shl(&mut r, __eris_bi_set(&mut r, f), eu + 1 + sh_u);
        ns = __eris_bi_set(&mut s, if unequal { 4u64 } else { 2u64 });
        nmp = __eris_bi_shl(&mut mp, __eris_bi_set(&mut mp, 1u64), eu + sh_u);
        nmm = __eris_bi_shl(&mut mm, __eris_bi_set(&mut mm, 1u64), eu);
    } else {
        let eu = (-e) as usize;
        nr = __eris_bi_set(&mut r, f << ((1 + sh_u) as u64));
        ns = __eris_bi_shl(&mut s, __eris_bi_set(&mut s, 1u64), eu + 1 + sh_u);
        nmp = __eris_bi_set(&mut mp, if unequal { 2u64 } else { 1u64 });
        nmm = __eris_bi_set(&mut mm, 1u64);
    }
    let bl = (63u32 - f.leading_zeros()) as i64;
    let mut k = ((e + bl) * 78913i64) >> 18i64;
    if k < 0 {
        let ku = (-k) as usize;
        nr = __eris_bi_shl(&mut r, __eris_bi_mul_pow5(&mut r, nr, ku), ku);
        nmp = __eris_bi_shl(&mut mp, __eris_bi_mul_pow5(&mut mp, nmp, ku), ku);
        nmm = __eris_bi_shl(&mut mm, __eris_bi_mul_pow5(&mut mm, nmm, ku), ku);
    } else if k > 0 {
        let ku = k as usize;
        ns = __eris_bi_shl(&mut s, __eris_bi_mul_pow5(&mut s, ns, ku), ku);
    }
    loop {
        let nt = __eris_bi_add_into(&mut tmp, &r, nr, &mp, nmp);
        let c = __eris_bi_cmp(&tmp, nt, &s, ns);
        if c > 0 || (even && c == 0) {
            ns = __eris_bi_mul_u32(&mut s, ns, 10u64);
            k += 1;
        } else {
            break;
        }
    }
    loop {
        let nt0 = __eris_bi_add_into(&mut tmp, &r, nr, &mp, nmp);
        let nt = __eris_bi_mul_u32(&mut tmp, nt0, 10u64);
        let c = __eris_bi_cmp(&tmp, nt, &s, ns);
        if c < 0 || (!even && c == 0) {
            nr = __eris_bi_mul_u32(&mut r, nr, 10u64);
            nmp = __eris_bi_mul_u32(&mut mp, nmp, 10u64);
            nmm = __eris_bi_mul_u32(&mut mm, nmm, 10u64);
            k -= 1;
        } else {
            break;
        }
    }
    let mut nd: usize = 0;
    loop {
        nr = __eris_bi_mul_u32(&mut r, nr, 10u64);
        let mut d: u8 = 0;
        while __eris_bi_cmp(&r, nr, &s, ns) >= 0 {
            nr = __eris_bi_sub(&mut r, nr, &s, ns);
            d += 1;
        }
        nmp = __eris_bi_mul_u32(&mut mp, nmp, 10u64);
        nmm = __eris_bi_mul_u32(&mut mm, nmm, 10u64);
        let c_lo = __eris_bi_cmp(&r, nr, &mm, nmm);
        let low = if even { c_lo <= 0 } else { c_lo < 0 };
        let nt = __eris_bi_add_into(&mut tmp, &r, nr, &mp, nmp);
        let c_hi = __eris_bi_cmp(&tmp, nt, &s, ns);
        let high = if even { c_hi >= 0 } else { c_hi > 0 };
        if low && !high {
            digits[nd] = d + 48u8;
            nd += 1;
            break;
        } else if high && !low {
            digits[nd] = d + 49u8;
            nd += 1;
            break;
        } else if low && high {
            __eris_bi_copy(&mut tmp, &r, nr);
            let nt2 = __eris_bi_shl(&mut tmp, nr, 1);
            let cm = __eris_bi_cmp(&tmp, nt2, &s, ns);
            let fin = if cm < 0 { d } else if cm > 0 { d + 1 } else if (d & 1u8) == 0u8 { d } else { d + 1 };
            digits[nd] = fin + 48u8;
            nd += 1;
            break;
        }
        digits[nd] = d + 48u8;
        nd += 1;
    }
    (nd, k)
}

pub fn __eris_fmt_f64(x: f64) -> String {
    let bits = x.to_bits();
    let neg = (bits >> 63u64) != 0u64;
    let exp_bits = (bits >> 52u64) & 0x7FFu64;
    let mant = bits & 0x000F_FFFF_FFFF_FFFFu64;
    if exp_bits == 0x7FFu64 {
        if mant != 0u64 {
            return String::from("NaN");
        }
        return if neg { String::from("-inf") } else { String::from("inf") };
    }
    let mut out = String::with_capacity(32);
    if neg {
        out.push_byte(45u8);
    }
    if exp_bits == 0u64 && mant == 0u64 {
        out.push_byte(48u8);
        return out;
    }
    let e = if exp_bits == 0u64 { -1074i64 } else { (exp_bits as i64) - 1075i64 };
    let f = if exp_bits == 0u64 { mant } else { (1u64 << 52u64) | mant };
    let unequal = exp_bits > 1u64 && mant == 0u64;
    let mut digits: [u8; 24] = [0u8; 24];
    let (nd, k) = __eris_dragon4_digits(f, e, unequal, &mut digits);
    if k <= 0 {
        out.push_byte(48u8);
        out.push_byte(46u8);
        let mut z: i64 = 0;
        let nz = -k;
        while z < nz {
            out.push_byte(48u8);
            z += 1;
        }
        let mut i: usize = 0;
        while i < nd {
            out.push_byte(digits[i]);
            i += 1;
        }
    } else if (k as usize) >= nd {
        let mut i: usize = 0;
        while i < nd {
            out.push_byte(digits[i]);
            i += 1;
        }
        let mut z = nd;
        let ku = k as usize;
        while z < ku {
            out.push_byte(48u8);
            z += 1;
        }
    } else {
        let ku = k as usize;
        let mut i: usize = 0;
        while i < ku {
            out.push_byte(digits[i]);
            i += 1;
        }
        out.push_byte(46u8);
        while i < nd {
            out.push_byte(digits[i]);
            i += 1;
        }
    }
    out
}
