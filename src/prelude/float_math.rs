// Pure-Rust IEEE-754 double-precision transcendental math library (zero libm/libc).
// Lazily injected only when user code invokes transcendental `f64` methods.

fn __eris_f64_ldexp(x: f64, k: i64) -> f64 {
    if k > 1023i64 {
        return f64::INFINITY;
    }
    if k < -1074i64 {
        return 0.0;
    }
    if k >= -1022i64 {
        let scale: f64 = f64::from_bits(((k + 1023i64) as u64) << 52u64);
        return x * scale;
    }
    let s1: f64 = f64::from_bits(((k + 1023i64 + 54i64) as u64) << 52u64);
    let s2: f64 = f64::from_bits((969u64) << 52u64); // 2^-54
    (x * s1) * s2
}

fn __eris_f64_exp_kernel(r: f64) -> f64 {
    let mut p: f64 = 1.0 / 479001600.0;
    p = p.mul_add(r, 1.0 / 39916800.0);
    p = p.mul_add(r, 1.0 / 3628800.0);
    p = p.mul_add(r, 1.0 / 362880.0);
    p = p.mul_add(r, 1.0 / 40320.0);
    p = p.mul_add(r, 1.0 / 5040.0);
    p = p.mul_add(r, 1.0 / 720.0);
    p = p.mul_add(r, 1.0 / 120.0);
    p = p.mul_add(r, 1.0 / 24.0);
    p = p.mul_add(r, 1.0 / 6.0);
    p = p.mul_add(r, 0.5);
    p = p.mul_add(r, 1.0);
    p.mul_add(r, 1.0)
}

fn __eris_f64_exp(x: f64) -> f64 {
    if x != x {
        return f64::NAN;
    }
    if x >= 709.782712893384 {
        return f64::INFINITY;
    }
    if x <= -745.1332191019412 {
        return 0.0;
    }
    if x == 0.0 {
        return 1.0;
    }
    let inv_ln2: f64 = 1.4426950408889634;
    let kf: f64 = if x >= 0.0 { (x * inv_ln2 + 0.5).trunc() } else { (x * inv_ln2 - 0.5).trunc() };
    let k: i64 = kf as i64;
    let ln2_hi: f64 = 6.93147180369123816490e-01;
    let ln2_lo: f64 = 1.90821492927058770002e-10;
    let r: f64 = (x - kf * ln2_hi) - kf * ln2_lo;
    __eris_f64_ldexp(__eris_f64_exp_kernel(r), k)
}

fn __eris_f64_exp2(x: f64) -> f64 {
    if x != x {
        return f64::NAN;
    }
    if x >= 1024.0 {
        return f64::INFINITY;
    }
    if x <= -1075.0 {
        return 0.0;
    }
    let kf: f64 = x.round();
    let k: i64 = kf as i64;
    let f: f64 = x - kf;
    if f == 0.0 {
        return __eris_f64_ldexp(1.0, k);
    }
    let r: f64 = f * 0.6931471805599453;
    __eris_f64_ldexp(__eris_f64_exp_kernel(r), k)
}

fn __eris_f64_ln_mantissa(m: f64) -> f64 {
    let s: f64 = (m - 1.0) / (m + 1.0);
    let s2: f64 = s * s;
    let mut p: f64 = 1.0 / 19.0;
    p = p.mul_add(s2, 1.0 / 17.0);
    p = p.mul_add(s2, 1.0 / 15.0);
    p = p.mul_add(s2, 1.0 / 13.0);
    p = p.mul_add(s2, 1.0 / 11.0);
    p = p.mul_add(s2, 1.0 / 9.0);
    p = p.mul_add(s2, 1.0 / 7.0);
    p = p.mul_add(s2, 1.0 / 5.0);
    p = p.mul_add(s2, 1.0 / 3.0);
    p = p.mul_add(s2, 1.0);
    2.0 * s * p
}

fn __eris_f64_ln(x: f64) -> f64 {
    if x != x || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    let mut v: f64 = x;
    let mut e: i64 = 0i64;
    if v < 2.2250738585072014e-308 {
        v = v * f64::from_bits(1077u64 << 52u64); // * 2^54
        e = -54i64;
    }
    let bits: u64 = v.to_bits();
    let exp_raw: i64 = (((bits >> 52u64) & 2047u64) as i64) - 1023i64;
    e = e + exp_raw;
    let mut m: f64 = f64::from_bits((bits & 4503599627370495u64) | (1023u64 << 52u64));
    if m > 1.4142135623730951 {
        m = m * 0.5;
        e = e + 1i64;
    }
    let lm: f64 = __eris_f64_ln_mantissa(m);
    let ef: f64 = e as f64;
    let ln2_hi: f64 = 6.93147180369123816490e-01;
    let ln2_lo: f64 = 1.90821492927058770002e-10;
    ef * ln2_hi + (lm + ef * ln2_lo)
}

fn __eris_f64_log2(x: f64) -> f64 {
    if x != x || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    let mut v: f64 = x;
    let mut e: i64 = 0i64;
    if v < 2.2250738585072014e-308 {
        v = v * f64::from_bits(1077u64 << 52u64);
        e = -54i64;
    }
    let bits: u64 = v.to_bits();
    let exp_raw: i64 = (((bits >> 52u64) & 2047u64) as i64) - 1023i64;
    e = e + exp_raw;
    let mut m: f64 = f64::from_bits((bits & 4503599627370495u64) | (1023u64 << 52u64));
    if m > 1.4142135623730951 {
        m = m * 0.5;
        e = e + 1i64;
    }
    if m == 1.0 {
        return e as f64;
    }
    (e as f64) + __eris_f64_ln_mantissa(m) * 1.4426950408889634
}

fn __eris_f64_log10(x: f64) -> f64 {
    __eris_f64_ln(x) * 0.4342944819032518
}

fn __eris_f64_k_sin(r: f64) -> f64 {
    let r2: f64 = r * r;
    let mut p: f64 = 1.0 / 355687428096000.0; // 1/17!
    p = p.mul_add(r2, -1.0 / 1307674368000.0); // -1/15!
    p = p.mul_add(r2, 1.0 / 6227020800.0);     // 1/13!
    p = p.mul_add(r2, -1.0 / 39916800.0);      // -1/11!
    p = p.mul_add(r2, 1.0 / 362880.0);         // 1/9!
    p = p.mul_add(r2, -1.0 / 5040.0);          // -1/7!
    p = p.mul_add(r2, 1.0 / 120.0);            // 1/5!
    p = p.mul_add(r2, -1.0 / 6.0);             // -1/3!
    (r * r2).mul_add(p, r)
}

fn __eris_f64_k_cos(r: f64) -> f64 {
    let r2: f64 = r * r;
    let mut p: f64 = -1.0 / 6402373705728000.0; // -1/18!
    p = p.mul_add(r2, 1.0 / 20922789888000.0);  // 1/16!
    p = p.mul_add(r2, -1.0 / 87178291200.0);    // -1/14!
    p = p.mul_add(r2, 1.0 / 479001600.0);       // 1/12!
    p = p.mul_add(r2, -1.0 / 3628800.0);        // -1/10!
    p = p.mul_add(r2, 1.0 / 40320.0);           // 1/8!
    p = p.mul_add(r2, -1.0 / 720.0);            // -1/6!
    p = p.mul_add(r2, 1.0 / 24.0);              // 1/4!
    (r2 * r2).mul_add(p, 1.0 - 0.5 * r2)
}

fn __eris_f64_sin(x: f64) -> f64 {
    if x != x || x == f64::INFINITY || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let inv_pio2: f64 = 0.6366197723675814;
    let nf: f64 = (x * inv_pio2).round();
    let n: i64 = nf as i64;
    let pio2_1: f64 = 1.57079632673412561417e+00;
    let pio2_2: f64 = 6.07710050650619224932e-11;
    let pio2_3: f64 = 2.02226624879595063154e-21;
    let r: f64 = ((x - nf * pio2_1) - nf * pio2_2) - nf * pio2_3;
    let q: i64 = n & 3i64;
    if q == 0i64 {
        __eris_f64_k_sin(r)
    } else if q == 1i64 {
        __eris_f64_k_cos(r)
    } else if q == 2i64 {
        -__eris_f64_k_sin(r)
    } else {
        -__eris_f64_k_cos(r)
    }
}

fn __eris_f64_cos(x: f64) -> f64 {
    if x != x || x == f64::INFINITY || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    let inv_pio2: f64 = 0.6366197723675814;
    let nf: f64 = (x * inv_pio2).round();
    let n: i64 = nf as i64;
    let pio2_1: f64 = 1.57079632673412561417e+00;
    let pio2_2: f64 = 6.07710050650619224932e-11;
    let pio2_3: f64 = 2.02226624879595063154e-21;
    let r: f64 = ((x - nf * pio2_1) - nf * pio2_2) - nf * pio2_3;
    let q: i64 = n & 3i64;
    if q == 0i64 {
        __eris_f64_k_cos(r)
    } else if q == 1i64 {
        -__eris_f64_k_sin(r)
    } else if q == 2i64 {
        -__eris_f64_k_cos(r)
    } else {
        __eris_f64_k_sin(r)
    }
}

fn __eris_f64_tan(x: f64) -> f64 {
    if x != x || x == f64::INFINITY || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    __eris_f64_sin(x) / __eris_f64_cos(x)
}

fn __eris_f64_atan(x: f64) -> f64 {
    if x != x {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let neg: bool = (x.to_bits() >> 63u64) != 0u64;
    let mut ax: f64 = x.abs();
    if ax == f64::INFINITY {
        return if neg { -1.5707963267948966 } else { 1.5707963267948966 };
    }
    let mut inv: bool = false;
    if ax > 1.0 {
        ax = 1.0 / ax;
        inv = true;
    }
    let mut shifted: bool = false;
    if ax > 0.2679491924311227 {
        let sqrt3: f64 = 1.7320508075688772;
        ax = (ax * sqrt3 - 1.0) / (sqrt3 + ax);
        shifted = true;
    }
    let a2: f64 = ax * ax;
    let mut p: f64 = -1.0 / 23.0;
    p = p.mul_add(a2, 1.0 / 21.0);
    p = p.mul_add(a2, -1.0 / 19.0);
    p = p.mul_add(a2, 1.0 / 17.0);
    p = p.mul_add(a2, -1.0 / 15.0);
    p = p.mul_add(a2, 1.0 / 13.0);
    p = p.mul_add(a2, -1.0 / 11.0);
    p = p.mul_add(a2, 1.0 / 9.0);
    p = p.mul_add(a2, -1.0 / 7.0);
    p = p.mul_add(a2, 1.0 / 5.0);
    p = p.mul_add(a2, -1.0 / 3.0);
    let mut res: f64 = (ax * a2).mul_add(p, ax);
    if shifted {
        res = res + 0.5235987755982989; // PI / 6
    }
    if inv {
        res = 1.5707963267948966 - res; // PI / 2 - res
    }
    if neg { -res } else { res }
}

fn __eris_f64_atan2(y: f64, x: f64) -> f64 {
    if y != y || x != x {
        return f64::NAN;
    }
    let pi: f64 = 3.141592653589793;
    let pio2: f64 = 1.5707963267948966;
    let yneg: bool = (y.to_bits() >> 63u64) != 0u64;
    let xneg: bool = (x.to_bits() >> 63u64) != 0u64;
    if y == 0.0 {
        if xneg {
            return if yneg { -pi } else { pi };
        }
        return y;
    }
    if x == 0.0 {
        return if yneg { -pio2 } else { pio2 };
    }
    let yinf: bool = y.abs() == f64::INFINITY;
    let xinf: bool = x.abs() == f64::INFINITY;
    if yinf && xinf {
        let q: f64 = if xneg { 0.75 * pi } else { 0.25 * pi };
        return if yneg { -q } else { q };
    }
    if xinf {
        return if xneg { if yneg { -pi } else { pi } } else { if yneg { -0.0 } else { 0.0 } };
    }
    if yinf {
        return if yneg { -pio2 } else { pio2 };
    }
    let a: f64 = __eris_f64_atan(y / x);
    if x > 0.0 {
        a
    } else if y >= 0.0 {
        a + pi
    } else {
        a - pi
    }
}

fn __eris_f64_asin(x: f64) -> f64 {
    if x != x || x < -1.0 || x > 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return 1.5707963267948966;
    }
    if x == -1.0 {
        return -1.5707963267948966;
    }
    __eris_f64_atan2(x, (1.0 - x * x).sqrt())
}

fn __eris_f64_acos(x: f64) -> f64 {
    if x != x || x < -1.0 || x > 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return 0.0;
    }
    if x == -1.0 {
        return 3.141592653589793;
    }
    __eris_f64_atan2((1.0 - x * x).sqrt(), x)
}

fn __eris_f64_powf(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x != x || y != y {
        return f64::NAN;
    }
    let y_is_int: bool = y.abs() < 4503599627370496.0 && y.trunc() == y;
    if y_is_int && y.abs() <= 1024.0 {
        let mut e: i64 = y as i64;
        let mut base: f64 = x;
        if e < 0i64 {
            base = 1.0 / base;
            e = -e;
        }
        let mut acc: f64 = 1.0;
        let mut ue: u64 = e as u64;
        while ue > 0u64 {
            if (ue & 1u64) != 0u64 {
                acc = acc * base;
            }
            ue = ue >> 1u64;
            if ue > 0u64 {
                base = base * base;
            }
        }
        return acc;
    }
    if x == 0.0 {
        return if y > 0.0 { 0.0 } else { f64::INFINITY };
    }
    if x < 0.0 {
        if !y_is_int {
            return f64::NAN;
        }
        let yi: i64 = y as i64;
        let mag: f64 = __eris_f64_exp(y * __eris_f64_ln(-x));
        return if (yi & 1i64) != 0i64 { -mag } else { mag };
    }
    if x == f64::INFINITY {
        return if y > 0.0 { f64::INFINITY } else { 0.0 };
    }
    __eris_f64_exp(y * __eris_f64_ln(x))
}

fn __eris_f64_hypot(x: f64, y: f64) -> f64 {
    let ax: f64 = x.abs();
    let ay: f64 = y.abs();
    if ax == f64::INFINITY || ay == f64::INFINITY {
        return f64::INFINITY;
    }
    if ax != ax || ay != ay {
        return f64::NAN;
    }
    let hi: f64 = if ax >= ay { ax } else { ay };
    let lo: f64 = if ax >= ay { ay } else { ax };
    if hi == 0.0 {
        return 0.0;
    }
    let r: f64 = lo / hi;
    hi * (1.0 + r * r).sqrt()
}

fn __eris_f64_cbrt(x: f64) -> f64 {
    if x != x || x == 0.0 || x == f64::INFINITY || x == f64::NEG_INFINITY {
        return x;
    }
    let neg: bool = x < 0.0;
    let mut ax: f64 = x.abs();
    let mut scale: f64 = 1.0;
    if ax < 2.2250738585072014e-308 {
        ax = ax * f64::from_bits(1077u64 << 52u64); // * 2^54
        scale = f64::from_bits(1005u64 << 52u64);   // * 2^-18
    }
    let bits: u64 = ax.to_bits();
    let guess_bits: u64 = (bits / 3u64) + 3071303813748162560u64;
    let mut y: f64 = f64::from_bits(guess_bits);
    let mut it: i64 = 0i64;
    while it < 6i64 {
        y = (2.0 * y + ax / (y * y)) / 3.0;
        it = it + 1i64;
    }
    let res: f64 = y * scale;
    if neg { -res } else { res }
}

fn __eris_f64_sinh(x: f64) -> f64 {
    if x != x {
        return f64::NAN;
    }
    let ax: f64 = x.abs();
    if ax < 1.0e-4 {
        return x * (1.0 + (x * x) / 6.0);
    }
    if ax > 709.782712893384 {
        let v: f64 = __eris_f64_exp(ax - 0.6931471805599453);
        return if x < 0.0 { -v } else { v };
    }
    let ep: f64 = __eris_f64_exp(x);
    let em: f64 = 1.0 / ep;
    0.5 * (ep - em)
}

fn __eris_f64_cosh(x: f64) -> f64 {
    if x != x {
        return f64::NAN;
    }
    let ax: f64 = x.abs();
    if ax > 709.782712893384 {
        return __eris_f64_exp(ax - 0.6931471805599453);
    }
    let ep: f64 = __eris_f64_exp(ax);
    0.5 * (ep + 1.0 / ep)
}

fn __eris_f64_tanh(x: f64) -> f64 {
    if x != x {
        return f64::NAN;
    }
    let ax: f64 = x.abs();
    if ax > 20.0 {
        return if x < 0.0 { -1.0 } else { 1.0 };
    }
    if ax < 1.0e-4 {
        return x * (1.0 - (x * x) / 3.0);
    }
    let em2: f64 = __eris_f64_exp(-2.0 * ax);
    let v: f64 = (1.0 - em2) / (1.0 + em2);
    if x < 0.0 { -v } else { v }
}
