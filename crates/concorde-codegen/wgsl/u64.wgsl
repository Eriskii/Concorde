// Minimal unsigned 64-bit helpers over two u32 words (WGSL has no 64-bit integers).
// `U64(lo, hi)` matches the little-endian layout of a Rust `u64` in memory.

struct U64 {
    lo: u32,
    hi: u32,
}

fn u64_from32(v: u32) -> U64 { return U64(v, 0u); }

fn u64_add(a: U64, b: U64) -> U64 {
    let lo = a.lo + b.lo;
    let carry = select(0u, 1u, lo < a.lo);
    return U64(lo, a.hi + b.hi + carry);
}

fn u64_add32(a: U64, b: u32) -> U64 {
    return u64_add(a, U64(b, 0u));
}

fn u64_sub(a: U64, b: U64) -> U64 {
    let borrow = select(0u, 1u, a.lo < b.lo);
    return U64(a.lo - b.lo, a.hi - b.hi - borrow);
}

fn u64_not(a: U64) -> U64 { return U64(~a.lo, ~a.hi); }
fn u64_and(a: U64, b: U64) -> U64 { return U64(a.lo & b.lo, a.hi & b.hi); }
fn u64_or(a: U64, b: U64) -> U64 { return U64(a.lo | b.lo, a.hi | b.hi); }
fn u64_xor(a: U64, b: U64) -> U64 { return U64(a.lo ^ b.lo, a.hi ^ b.hi); }

fn u64_shl(a: U64, n: u32) -> U64 {
    if (n == 0u) { return a; }
    if (n >= 64u) { return U64(0u, 0u); }
    if (n >= 32u) { return U64(0u, a.lo << (n - 32u)); }
    return U64(a.lo << n, (a.hi << n) | (a.lo >> (32u - n)));
}

fn u64_shr(a: U64, n: u32) -> U64 {
    if (n == 0u) { return a; }
    if (n >= 64u) { return U64(0u, 0u); }
    if (n >= 32u) { return U64(a.hi >> (n - 32u), 0u); }
    return U64((a.lo >> n) | (a.hi << (32u - n)), a.hi >> n);
}

fn u64_sar(a: U64, n: u32) -> U64 {
    if (n == 0u) { return a; }
    let neg = (a.hi & 0x80000000u) != 0u;
    let sign = select(0u, 0xFFFFFFFFu, neg);
    if (n >= 64u) { return U64(sign, sign); }
    if (n >= 32u) {
        let k = n - 32u;
        var lo = a.hi >> k;
        if (neg && k != 0u) {
            lo = lo | (0xFFFFFFFFu << (32u - k));
        }
        return U64(lo, sign);
    }
    let hi = (a.hi >> n) | select(0u, 0xFFFFFFFFu << (32u - n), neg);
    let lo = (a.lo >> n) | (a.hi << (32u - n));
    return U64(lo, hi);
}

fn mul_hi_u32(x: u32, y: u32) -> u32 {
    let x0 = x & 0xFFFFu;
    let x1 = x >> 16u;
    let y0 = y & 0xFFFFu;
    let y1 = y >> 16u;
    let p00 = x0 * y0;
    let p01 = x0 * y1;
    let p10 = x1 * y0;
    let p11 = x1 * y1;
    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    return p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
}

fn u64_mul32(a: U64, m: u32) -> U64 {
    return U64(a.lo * m, mul_hi_u32(a.lo, m) + a.hi * m);
}

fn u64_eq(a: U64, b: U64) -> bool { return a.lo == b.lo && a.hi == b.hi; }

fn u64_lt(a: U64, b: U64) -> bool {
    if (a.hi != b.hi) {
        return a.hi < b.hi;
    }
    return a.lo < b.lo;
}

fn u64_le(a: U64, b: U64) -> bool {
    if (a.hi != b.hi) {
        return a.hi < b.hi;
    }
    return a.lo <= b.lo;
}

fn u64_lt_u32(a: U64, b: u32) -> bool { return a.hi == 0u && a.lo < b; }


/// Signed 26-bit range check on the low 64-bit two's-complement value.
fn u64_in_i26(a: U64) -> bool {
    let neg = (a.lo & 0x02000000u) != 0u;
    if (a.hi != select(0u, 0xFFFFFFFFu, neg)) { return false; }
    return (a.lo >> 25u) == select(0u, 0x7Fu, neg);
}

/// Signed 19-bit range check on the low 64-bit two's-complement value.
fn u64_in_i19(a: U64) -> bool {
    let neg = (a.lo & 0x00040000u) != 0u;
    if (a.hi != select(0u, 0xFFFFFFFFu, neg)) { return false; }
    return (a.lo >> 18u) == select(0u, 0x3FFFu, neg);
}

/// Signed 21-bit range check.
fn u64_in_i21(a: U64) -> bool {
    let neg = (a.lo & 0x00100000u) != 0u;
    if (a.hi != select(0u, 0xFFFFFFFFu, neg)) { return false; }
    return (a.lo >> 20u) == select(0u, 0xFFFu, neg);
}

/// Signed 32-bit range check.
fn u64_in_i32(a: U64) -> bool {
    let neg = (a.lo & 0x80000000u) != 0u;
    return a.hi == select(0u, 0xFFFFFFFFu, neg);
}
