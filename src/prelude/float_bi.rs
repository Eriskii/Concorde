pub fn __eris_bi_set(a: &mut [u64], v: u64) -> usize {
    if v == 0u64 {
        return 0;
    }
    a[0] = v & 0xFFFF_FFFFu64;
    let hi = v >> 32u64;
    if hi != 0u64 {
        a[1] = hi;
        2
    } else {
        1
    }
}

pub fn __eris_bi_mul_u32(a: &mut [u64], n: usize, m: u64) -> usize {
    let mut carry: u64 = 0;
    let mut i: usize = 0;
    while i < n {
        let p = a[i] * m + carry;
        a[i] = p & 0xFFFF_FFFFu64;
        carry = p >> 32u64;
        i += 1;
    }
    let mut nn = n;
    while carry > 0u64 {
        a[nn] = carry & 0xFFFF_FFFFu64;
        carry >>= 32u64;
        nn += 1;
    }
    nn
}

pub fn __eris_bi_mul_pow5(a: &mut [u64], n_in: usize, k_in: usize) -> usize {
    let mut n = n_in;
    let mut k = k_in;
    while k >= 13 {
        n = __eris_bi_mul_u32(a, n, 1220703125u64);
        k -= 13;
    }
    if k > 0 {
        let mut p: u64 = 1;
        let mut j: usize = 0;
        while j < k {
            p *= 5u64;
            j += 1;
        }
        n = __eris_bi_mul_u32(a, n, p);
    }
    n
}

pub fn __eris_bi_shl(a: &mut [u64], n: usize, bits: usize) -> usize {
    if n == 0 || bits == 0 {
        return n;
    }
    let w = bits >> 5;
    let b = (bits & 31) as u64;
    if b == 0u64 {
        let mut i = n;
        while i > 0 {
            i -= 1;
            a[i + w] = a[i];
        }
        let mut z: usize = 0;
        while z < w {
            a[z] = 0u64;
            z += 1;
        }
        return n + w;
    }
    let rb = 32u64 - b;
    let top = a[n - 1] >> rb;
    let extra: usize = if top != 0u64 {
        a[n + w] = top;
        1
    } else {
        0
    };
    let mut i = n - 1;
    while i > 0 {
        a[i + w] = ((a[i] << b) | (a[i - 1] >> rb)) & 0xFFFF_FFFFu64;
        i -= 1;
    }
    a[w] = (a[0] << b) & 0xFFFF_FFFFu64;
    let mut z: usize = 0;
    while z < w {
        a[z] = 0u64;
        z += 1;
    }
    n + w + extra
}

pub fn __eris_bi_shr1(a: &mut [u64], n_in: usize) -> usize {
    let mut n = n_in;
    let mut carry: u64 = 0;
    let mut i = n;
    while i > 0 {
        i -= 1;
        let v = a[i];
        a[i] = (v >> 1u64) | (carry << 31u64);
        carry = v & 1u64;
    }
    while n > 0 && a[n - 1] == 0u64 {
        n -= 1;
    }
    n
}

pub fn __eris_bi_cmp(a: &[u64], na: usize, b: &[u64], nb: usize) -> i64 {
    if na != nb {
        return if na > nb { 1 } else { -1 };
    }
    let mut i = na;
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return if a[i] > b[i] { 1 } else { -1 };
        }
    }
    0
}

pub fn __eris_bi_add_into(dst: &mut [u64], a: &[u64], na: usize, b: &[u64], nb: usize) -> usize {
    let m = if na > nb { na } else { nb };
    let mut carry: u64 = 0;
    let mut i: usize = 0;
    while i < m {
        let av = if i < na { a[i] } else { 0u64 };
        let bv = if i < nb { b[i] } else { 0u64 };
        let s = av + bv + carry;
        dst[i] = s & 0xFFFF_FFFFu64;
        carry = s >> 32u64;
        i += 1;
    }
    if carry != 0u64 {
        dst[m] = carry;
        m + 1
    } else {
        m
    }
}

pub fn __eris_bi_sub(a: &mut [u64], n_in: usize, b: &[u64], nb: usize) -> usize {
    let mut na = n_in;
    let mut borrow: u64 = 0;
    let mut i: usize = 0;
    while i < na {
        let bv = (if i < nb { b[i] } else { 0u64 }) + borrow;
        if a[i] >= bv {
            a[i] -= bv;
            borrow = 0u64;
        } else {
            a[i] = (a[i] + 0x1_0000_0000u64) - bv;
            borrow = 1u64;
        }
        i += 1;
    }
    while na > 0 && a[na - 1] == 0u64 {
        na -= 1;
    }
    na
}

pub fn __eris_bi_bitlen(a: &[u64], n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let top = a[n - 1];
    let lz = top.leading_zeros() as usize;
    (n - 1) * 32 + (64 - lz)
}

pub fn __eris_bi_copy(dst: &mut [u64], src: &[u64], n: usize) {
    let mut i: usize = 0;
    while i < n {
        dst[i] = src[i];
        i += 1;
    }
}
