// Shared WGSL helpers for the superoptimizer evaluator kernels
// (port of shaders/superopt_eval.metal).
//
// WGSL has no 64-bit integers, so every Metal `ulong`/`GpuVal128` lane is represented by a pair of
// u32 words (`U64 { lo, hi }`, little-endian). All kernels use the shared WebGPU offset-table binding
// layout: binding 0 = candidate/seed buffer, binding 1 = packed vectors, binding 31 = byte-offset table.

@group(0) @binding(0) var<storage, read> cands_buf: array<u32>;
@group(0) @binding(1) var<storage, read> vecs: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

struct U64 {
    lo: u32,
    hi: u32,
}

struct Val128 {
    lo: U64,
    hi: U64,
}

struct SuperInst {
    word0: u32,
    imm: u32,
}

struct DivRem {
    q: U64,
    r: U64,
}

var<private> sregs: array<U64, 32>;
var<private> vregs: array<Val128, 32>;

// ============================================================================
// 64-bit unsigned/signed arithmetic over (lo, hi) u32 words
// ============================================================================

fn u64_zero() -> U64 { return U64(0u, 0u); }
fn u64_one() -> U64 { return U64(1u, 0u); }

fn u64_select(f: U64, t: U64, cond: bool) -> U64 {
    if (cond) { return t; }
    return f;
}
fn u64_from32(v: u32) -> U64 { return U64(v, 0u); }
fn u64_all_ones() -> U64 { return U64(0xFFFFFFFFu, 0xFFFFFFFFu); }

fn u64_from_lo_hi(lo: u32, hi: u32) -> U64 { return U64(lo, hi); }

fn u64_add(a: U64, b: U64) -> U64 {
    let lo = a.lo + b.lo;
    let carry = select(0u, 1u, lo < a.lo);
    return U64(lo, a.hi + b.hi + carry);
}

fn u64_sub(a: U64, b: U64) -> U64 {
    let borrow = select(0u, 1u, a.lo < b.lo);
    return U64(a.lo - b.lo, a.hi - b.hi - borrow);
}

fn u64_not(a: U64) -> U64 { return U64(~a.lo, ~a.hi); }
fn u64_and(a: U64, b: U64) -> U64 { return U64(a.lo & b.lo, a.hi & b.hi); }
fn u64_or(a: U64, b: U64) -> U64 { return U64(a.lo | b.lo, a.hi | b.hi); }
fn u64_xor(a: U64, b: U64) -> U64 { return U64(a.lo ^ b.lo, a.hi ^ b.hi); }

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

fn u64_mul_low(a: U64, b: U64) -> U64 {
    let lo = a.lo * b.lo;
    let hi = mul_hi_u32(a.lo, b.lo) + a.hi * b.lo + a.lo * b.hi;
    return U64(lo, hi);
}

fn u64_mul_full(a: U64, b: U64) -> Val128 {
    let p00_lo = a.lo * b.lo;
    let p00_hi = mul_hi_u32(a.lo, b.lo);
    let p01_lo = a.lo * b.hi;
    let p01_hi = mul_hi_u32(a.lo, b.hi);
    let p10_lo = a.hi * b.lo;
    let p10_hi = mul_hi_u32(a.hi, b.lo);
    let p11_lo = a.hi * b.hi;
    let p11_hi = mul_hi_u32(a.hi, b.hi);

    let s1 = p00_hi + p01_lo;
    let c1 = select(0u, 1u, s1 < p00_hi);
    let s2 = s1 + p10_lo;
    let c2 = select(0u, 1u, s2 < s1);
    let lo64 = U64(p00_lo, s2);

    var hl = p11_lo;
    var carry = 0u;
    let t1 = hl + p01_hi;
    carry = carry + select(0u, 1u, t1 < hl);
    hl = t1;
    let t2 = hl + p10_hi;
    carry = carry + select(0u, 1u, t2 < hl);
    hl = t2;
    let t3 = hl + c1;
    carry = carry + select(0u, 1u, t3 < hl);
    hl = t3;
    let t4 = hl + c2;
    carry = carry + select(0u, 1u, t4 < hl);
    hl = t4;
    let hi64 = U64(hl, p11_hi + carry);
    return Val128(lo64, hi64);
}

fn u64_mul_hi(a: U64, b: U64) -> U64 {
    return u64_mul_full(a, b).hi;
}

fn u64_mul_hi_signed(a: U64, b: U64) -> U64 {
    var hi = u64_mul_full(a, b).hi;
    if ((a.hi & 0x80000000u) != 0u) { hi = u64_sub(hi, b); }
    if ((b.hi & 0x80000000u) != 0u) { hi = u64_sub(hi, a); }
    return hi;
}

fn u64_shl(a: U64, n: u32) -> U64 {
    if (n == 0u) { return a; }
    if (n >= 64u) { return u64_zero(); }
    if (n >= 32u) {
        return U64(0u, a.lo << (n - 32u));
    }
    return U64(a.lo << n, (a.hi << n) | (a.lo >> (32u - n)));
}

fn u64_shr(a: U64, n: u32) -> U64 {
    if (n == 0u) { return a; }
    if (n >= 64u) { return u64_zero(); }
    if (n >= 32u) {
        return U64(a.hi >> (n - 32u), 0u);
    }
    return U64((a.lo >> n) | (a.hi << (32u - n)), a.hi >> n);
}

fn u64_sar(a: U64, n: u32) -> U64 {
    if (n == 0u) { return a; }
    let fill = select(0u, 0xFFFFFFFFu, (a.hi & 0x80000000u) != 0u);
    if (n >= 64u) {
        return U64(fill, fill);
    }
    if (n >= 32u) {
        let k = n - 32u;
        if (k == 0u) { return U64(a.hi, fill); }
        return U64((a.hi >> k) | (fill << (32u - k)), fill);
    }
    return U64((a.lo >> n) | (a.hi << (32u - n)), (a.hi >> n) | (fill << (32u - n)));
}

fn u64_rotl(a: U64, n: u32) -> U64 {
    let s = n & 63u;
    if (s == 0u) { return a; }
    return u64_or(u64_shl(a, s), u64_shr(a, 64u - s));
}

fn u64_eq(a: U64, b: U64) -> bool { return a.lo == b.lo && a.hi == b.hi; }
fn u64_ne(a: U64, b: U64) -> bool { return !u64_eq(a, b); }

fn u64_lt(a: U64, b: U64) -> bool {
    if (a.hi != b.hi) { return a.hi < b.hi; }
    return a.lo < b.lo;
}

fn u64_le(a: U64, b: U64) -> bool { return !u64_lt(b, a); }
fn u64_gt(a: U64, b: U64) -> bool { return u64_lt(b, a); }
fn u64_ge(a: U64, b: U64) -> bool { return !u64_lt(a, b); }

fn u64_is_neg(a: U64) -> bool { return (a.hi & 0x80000000u) != 0u; }

fn u64_slt(a: U64, b: U64) -> bool {
    let ah = bitcast<i32>(a.hi);
    let bh = bitcast<i32>(b.hi);
    if (ah != bh) { return ah < bh; }
    return a.lo < b.lo;
}

fn u64_sle(a: U64, b: U64) -> bool { return !u64_slt(b, a); }
fn u64_sgt(a: U64, b: U64) -> bool { return u64_slt(b, a); }
fn u64_sge(a: U64, b: U64) -> bool { return !u64_slt(a, b); }

fn u64_bit(a: U64, bit: u32) -> u32 {
    if (bit < 32u) { return (a.lo >> bit) & 1u; }
    return (a.hi >> (bit - 32u)) & 1u;
}

fn u64_low_mask(w: u32) -> U64 {
    if (w == 0u) { return u64_zero(); }
    if (w >= 64u) { return u64_all_ones(); }
    if (w < 32u) { return U64((1u << w) - 1u, 0u); }
    if (w == 32u) { return U64(0xFFFFFFFFu, 0u); }
    return U64(0xFFFFFFFFu, (1u << (w - 32u)) - 1u);
}

fn u64_sext(v: U64, bits: u32) -> U64 {
    if (bits >= 64u) { return v; }
    let sh = 64u - bits;
    return u64_sar(u64_shl(v, sh), sh);
}

fn u64_sext_u32(x: u32) -> U64 {
    return U64(x, select(0u, 0xFFFFFFFFu, (x & 0x80000000u) != 0u));
}

fn u64_clz(a: U64) -> u32 {
    if (a.hi != 0u) { return countLeadingZeros(a.hi); }
    return 32u + countLeadingZeros(a.lo);
}

fn u64_ctz(a: U64) -> u32 {
    if (a.lo != 0u) { return countTrailingZeros(a.lo); }
    return 32u + countTrailingZeros(a.hi);
}

fn u64_popcount(a: U64) -> u32 {
    return countOneBits(a.lo) + countOneBits(a.hi);
}

fn rev32(x: u32) -> u32 {
    var v = x;
    v = ((v & 0x55555555u) << 1u) | ((v >> 1u) & 0x55555555u);
    v = ((v & 0x33333333u) << 2u) | ((v >> 2u) & 0x33333333u);
    v = ((v & 0x0F0F0F0Fu) << 4u) | ((v >> 4u) & 0x0F0F0F0Fu);
    v = (v << 24u) | ((v & 0xFF00u) << 8u) | ((v >> 8u) & 0xFF00u) | (v >> 24u);
    return v;
}

fn u64_reverse_bits(a: U64) -> U64 {
    return U64(rev32(a.hi), rev32(a.lo));
}

fn bswap32(x: u32) -> u32 {
    return ((x & 0x000000FFu) << 24u) |
           ((x & 0x0000FF00u) << 8u) |
           ((x >> 8u) & 0x0000FF00u) |
           ((x >> 24u) & 0x000000FFu);
}

fn u64_bswap(a: U64) -> U64 {
    return U64(bswap32(a.hi), bswap32(a.lo));
}

fn swap16_word(x: u32) -> u32 {
    return ((x & 0x00FF00FFu) << 8u) | ((x >> 8u) & 0x00FF00FFu);
}

fn rev16_lanes(a: U64, bits: u32) -> U64 {
    if (bits == 8u) { return a; }
    return U64(swap16_word(a.lo), swap16_word(a.hi));
}

fn rev32_lanes(a: U64, bits: u32) -> U64 {
    if (bits == 8u) { return a; }
    if (bits == 16u) { return U64(swap16_word(a.lo), 0u); }
    if (bits == 32u) { return U64(bswap32(a.lo), 0u); }
    return U64(bswap32(a.lo), bswap32(a.hi));
}

fn rev64_bytes(a: U64, bits: u32) -> U64 {
    if (bits == 8u) { return a; }
    if (bits == 16u) { return U64(swap16_word(a.lo), 0u); }
    if (bits == 32u) { return U64(bswap32(a.lo), 0u); }
    return u64_bswap(a);
}

fn u64_divmod(a: U64, b: U64) -> DivRem {
    if (b.hi == 0u && b.lo == 0u) {
        return DivRem(u64_zero(), a);
    }
    if (b.hi == 0u && a.hi == 0u) {
        return DivRem(U64(a.lo / b.lo, 0u), U64(a.lo % b.lo, 0u));
    }
    var q = u64_zero();
    var r = u64_zero();
    for (var idx: u32 = 0u; idx < 64u; idx = idx + 1u) {
        let bit_idx = 63u - idx;
        let carry_out = (r.hi & 0x80000000u) != 0u;
        r = u64_shl(r, 1u);
        if (u64_bit(a, bit_idx) != 0u) { r.lo = r.lo | 1u; }
        q = u64_shl(q, 1u);
        if (carry_out || !u64_lt(r, b)) {
            r = u64_sub(r, b);
            q.lo = q.lo | 1u;
        }
    }
    return DivRem(q, r);
}

fn u64_rem_u32(a: U64, d: u32) -> u32 {
    if (d == 0u) { return 0u; }
    if (d <= 65536u) {
        var r = ((a.hi >> 16u) & 0xFFFFu) % d;
        r = ((r << 16u) + (a.hi & 0xFFFFu)) % d;
        r = ((r << 16u) + ((a.lo >> 16u) & 0xFFFFu)) % d;
        r = ((r << 16u) + (a.lo & 0xFFFFu)) % d;
        return r;
    }
    return u64_divmod(a, U64(d, 0u)).r.lo;
}

fn u64_width_min_signed(bits: u32) -> U64 {
    return u64_sar(U64(0u, 0x80000000u), 64u - bits);
}

fn u64_signed_div_width(ra: U64, rb: U64, bits: u32) -> U64 {
    let sa = u64_sext(ra, bits);
    let sb = u64_sext(rb, bits);
    let mn = u64_width_min_signed(bits);
    if (u64_eq(sb, u64_zero())) { return u64_zero(); }
    if (u64_eq(sa, mn) && u64_eq(sb, u64_all_ones())) { return mn; }
    let neg_a = u64_is_neg(sa);
    let neg_b = u64_is_neg(sb);
    var ma = sa;
    if (neg_a) { ma = u64_sub(u64_zero(), sa); }
    var mb = sb;
    if (neg_b) { mb = u64_sub(u64_zero(), sb); }
    var q = u64_divmod(ma, mb).q;
    if (neg_a != neg_b) { q = u64_sub(u64_zero(), q); }
    return q;
}

fn u64_signed_rem_width(ra: U64, rb: U64, bits: u32) -> U64 {
    let sa = u64_sext(ra, bits);
    let sb = u64_sext(rb, bits);
    let mn = u64_width_min_signed(bits);
    if (u64_eq(sb, u64_zero())) { return ra; }
    if (u64_eq(sa, mn) && u64_eq(sb, u64_all_ones())) { return u64_zero(); }
    let neg_a = u64_is_neg(sa);
    let neg_b = u64_is_neg(sb);
    var ma = sa;
    if (neg_a) { ma = u64_sub(u64_zero(), sa); }
    var mb = sb;
    if (neg_b) { mb = u64_sub(u64_zero(), sb); }
    var r = u64_divmod(ma, mb).r;
    if (neg_a) { r = u64_sub(u64_zero(), r); }
    return r;
}

fn clamp_u32(x: u32, lo: u32, hi: u32) -> u32 {
    return min(max(x, lo), hi);
}

// ============================================================================
// Vector-lane helpers (128-bit NEON-like super ops)
// ============================================================================

fn vec_bytes_word(a: u32, b: u32, mode: u32) -> u32 {
    var out = 0u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let sh = i * 8u;
        let ba = (a >> sh) & 0xFFu;
        let bb = (b >> sh) & 0xFFu;
        var r = 0u;
        if (mode == 0u) { r = (ba + bb) & 0xFFu; }
        else if (mode == 1u) { r = (ba - bb) & 0xFFu; }
        else if (mode == 2u) {
            let sa = select(i32(ba), i32(ba) - 256, ba >= 128u);
            let sb = select(i32(bb), i32(bb) - 256, bb >= 128u);
            r = select(bb, ba, sa < sb);
        } else if (mode == 3u) {
            let sa = select(i32(ba), i32(ba) - 256, ba >= 128u);
            let sb = select(i32(bb), i32(bb) - 256, bb >= 128u);
            r = select(bb, ba, sa > sb);
        } else if (mode == 4u) { r = min(ba, bb); }
        else if (mode == 5u) { r = max(ba, bb); }
        else if (mode == 6u) { r = select(0u, 0xFFu, ba == bb); }
        else { r = countOneBits(ba); }
        out = out | (r << sh);
    }
    return out;
}

fn vec_op_bytes(a: U64, b: U64, mode: u32) -> U64 {
    return U64(vec_bytes_word(a.lo, b.lo, mode), vec_bytes_word(a.hi, b.hi, mode));
}

fn vec_half_word(a: u32, b: u32, mode: u32) -> u32 {
    var out = 0u;
    for (var i: u32 = 0u; i < 2u; i = i + 1u) {
        let sh = i * 16u;
        let ha = (a >> sh) & 0xFFFFu;
        let hb = (b >> sh) & 0xFFFFu;
        var r = 0u;
        if (mode == 0u) { r = (ha + hb) & 0xFFFFu; }
        else if (mode == 1u) { r = (ha - hb) & 0xFFFFu; }
        else { r = (ha * hb) & 0xFFFFu; }
        out = out | (r << sh);
    }
    return out;
}

fn vec_op_halfs(a: U64, b: U64, mode: u32) -> U64 {
    return U64(vec_half_word(a.lo, b.lo, mode), vec_half_word(a.hi, b.hi, mode));
}

fn sar32(x: u32, n: u32) -> u32 {
    let s = n & 31u;
    if (s == 0u) { return x; }
    let fill = select(0u, 0xFFFFFFFFu, (x & 0x80000000u) != 0u);
    return (x >> s) | (fill << (32u - s));
}

fn vec_words_lane(a: u32, b: u32, mode: u32, sh_amt: u32) -> u32 {
    if (mode == 0u) { return a + b; }
    if (mode == 1u) { return a - b; }
    if (mode == 2u) { return a * b; }
    if (mode == 3u) {
        if (bitcast<i32>(a) < 0) { return 0u - a; }
        return a;
    }
    if (mode == 4u) { return select(b, a, bitcast<i32>(a) < bitcast<i32>(b)); }
    if (mode == 5u) { return select(b, a, bitcast<i32>(a) > bitcast<i32>(b)); }
    if (mode == 6u) { return min(a, b); }
    if (mode == 7u) { return max(a, b); }
    if (mode == 8u) { return select(0u, 0xFFFFFFFFu, a == b); }
    if (mode == 9u) { return select(0u, 0xFFFFFFFFu, bitcast<i32>(a) > bitcast<i32>(b)); }
    if (mode == 10u) { return a << (sh_amt & 31u); }
    if (mode == 11u) { return a >> (sh_amt & 31u); }
    if (mode == 12u) { return sar32(a, sh_amt & 31u); }
    return 0u;
}

fn vec_op_words(a: U64, b: U64, mode: u32, sh_amt: u32) -> U64 {
    return U64(vec_words_lane(a.lo, b.lo, mode, sh_amt), vec_words_lane(a.hi, b.hi, mode, sh_amt));
}

fn half_abs_signed(x: U64) -> U64 {
    if (u64_is_neg(x)) { return u64_sub(u64_zero(), x); }
    return x;
}

fn val_and(a: Val128, b: Val128) -> Val128 {
    return Val128(u64_and(a.lo, b.lo), u64_and(a.hi, b.hi));
}

fn val_or(a: Val128, b: Val128) -> Val128 {
    return Val128(u64_or(a.lo, b.lo), u64_or(a.hi, b.hi));
}

fn val_xor(a: Val128, b: Val128) -> Val128 {
    return Val128(u64_xor(a.lo, b.lo), u64_xor(a.hi, b.hi));
}

fn val_not(a: Val128) -> Val128 {
    return Val128(u64_not(a.lo), u64_not(a.hi));
}

// ============================================================================
// Packed vector storage access (GpuSuperVecs)
// ============================================================================

fn vecs_word(idx: u32) -> u32 {
    return vecs[(wgpu_off[1] >> 2u) + idx];
}

fn super_mask() -> U64 {
    return U64(vecs_word(4u), vecs_word(5u));
}

fn super_const(idx: u32) -> Val128 {
    let base = 8u + (idx & 7u) * 4u;
    return Val128(
        U64(vecs_word(base), vecs_word(base + 1u)),
        U64(vecs_word(base + 2u), vecs_word(base + 3u)),
    );
}

fn super_const_lo(idx: u32) -> U64 {
    let base = 8u + (idx & 7u) * 4u;
    return U64(vecs_word(base), vecs_word(base + 1u));
}

fn super_input(v: u32, i: u32) -> Val128 {
    let base = 40u + (v * 8u + i) * 4u;
    return Val128(
        U64(vecs_word(base), vecs_word(base + 1u)),
        U64(vecs_word(base + 2u), vecs_word(base + 3u)),
    );
}

fn super_expected(v: u32) -> Val128 {
    let base = 2088u + v * 4u;
    return Val128(
        U64(vecs_word(base), vecs_word(base + 1u)),
        U64(vecs_word(base + 2u), vecs_word(base + 3u)),
    );
}

// ============================================================================
// NEON 128-bit super ops
// ============================================================================

fn eval_neon_super(op: u32, a: Val128, b: Val128, c: Val128, imm32: u32) -> Val128 {
    switch (op) {
        case 3u: {
            return Val128(U64(imm32, select(0u, 0xFFFFFFFFu, (imm32 & 0x80000000u) != 0u)), u64_zero());
        }
        case 129u: { return super_const(imm32 & 7u); }
        case 87u: { return Val128(vec_op_bytes(a.lo, b.lo, 0u), vec_op_bytes(a.hi, b.hi, 0u)); }
        case 88u: { return Val128(vec_op_halfs(a.lo, b.lo, 0u), vec_op_halfs(a.hi, b.hi, 0u)); }
        case 89u: { return Val128(vec_op_words(a.lo, b.lo, 0u, 0u), vec_op_words(a.hi, b.hi, 0u, 0u)); }
        case 90u: { return Val128(u64_add(a.lo, b.lo), u64_add(a.hi, b.hi)); }
        case 91u: { return Val128(vec_op_bytes(a.lo, b.lo, 1u), vec_op_bytes(a.hi, b.hi, 1u)); }
        case 92u: { return Val128(vec_op_halfs(a.lo, b.lo, 1u), vec_op_halfs(a.hi, b.hi, 1u)); }
        case 93u: { return Val128(vec_op_words(a.lo, b.lo, 1u, 0u), vec_op_words(a.hi, b.hi, 1u, 0u)); }
        case 94u: { return Val128(u64_sub(a.lo, b.lo), u64_sub(a.hi, b.hi)); }
        case 95u: { return Val128(vec_op_words(a.lo, b.lo, 2u, 0u), vec_op_words(a.hi, b.hi, 2u, 0u)); }
        case 96u: { return Val128(vec_op_halfs(a.lo, b.lo, 2u), vec_op_halfs(a.hi, b.hi, 2u)); }
        case 97u: {
            return Val128(vec_op_words(a.lo, u64_zero(), 3u, 0u), vec_op_words(a.hi, u64_zero(), 3u, 0u));
        }
        case 98u: { return Val128(half_abs_signed(a.lo), half_abs_signed(a.hi)); }
        case 99u: { return Val128(vec_op_words(a.lo, b.lo, 4u, 0u), vec_op_words(a.hi, b.hi, 4u, 0u)); }
        case 100u: { return Val128(vec_op_words(a.lo, b.lo, 5u, 0u), vec_op_words(a.hi, b.hi, 5u, 0u)); }
        case 101u: { return Val128(vec_op_words(a.lo, b.lo, 6u, 0u), vec_op_words(a.hi, b.hi, 6u, 0u)); }
        case 102u: { return Val128(vec_op_words(a.lo, b.lo, 7u, 0u), vec_op_words(a.hi, b.hi, 7u, 0u)); }
        case 103u: { return Val128(vec_op_bytes(a.lo, b.lo, 2u), vec_op_bytes(a.hi, b.hi, 2u)); }
        case 104u: { return Val128(vec_op_bytes(a.lo, b.lo, 3u), vec_op_bytes(a.hi, b.hi, 3u)); }
        case 105u: { return Val128(vec_op_bytes(a.lo, b.lo, 4u), vec_op_bytes(a.hi, b.hi, 4u)); }
        case 106u: { return Val128(vec_op_bytes(a.lo, b.lo, 5u), vec_op_bytes(a.hi, b.hi, 5u)); }
        case 107u: { return Val128(vec_op_bytes(a.lo, b.lo, 6u), vec_op_bytes(a.hi, b.hi, 6u)); }
        case 108u: { return Val128(vec_op_words(a.lo, b.lo, 8u, 0u), vec_op_words(a.hi, b.hi, 8u, 0u)); }
        case 109u: { return Val128(vec_op_words(a.lo, b.lo, 9u, 0u), vec_op_words(a.hi, b.hi, 9u, 0u)); }
        case 110u: {
            var lo = u64_zero();
            if (u64_sgt(a.lo, b.lo)) { lo = u64_all_ones(); }
            var hi = u64_zero();
            if (u64_sgt(a.hi, b.hi)) { hi = u64_all_ones(); }
            return Val128(lo, hi);
        }
        case 111u: { return Val128(u64_and(a.lo, b.lo), u64_and(a.hi, b.hi)); }
        case 112u: { return Val128(u64_or(a.lo, b.lo), u64_or(a.hi, b.hi)); }
        case 113u: { return Val128(u64_xor(a.lo, b.lo), u64_xor(a.hi, b.hi)); }
        case 114u: { return Val128(u64_not(a.lo), u64_not(a.hi)); }
        case 115u: { return Val128(u64_and(a.lo, u64_not(b.lo)), u64_and(a.hi, u64_not(b.hi))); }
        case 116u: {
            let lo = u64_or(u64_and(a.lo, b.lo), u64_and(u64_not(a.lo), c.lo));
            let hi = u64_or(u64_and(a.hi, b.hi), u64_and(u64_not(a.hi), c.hi));
            return Val128(lo, hi);
        }
        case 117u: {
            let lo = u64_or(u64_and(c.lo, b.lo), u64_and(u64_not(c.lo), a.lo));
            let hi = u64_or(u64_and(c.hi, b.hi), u64_and(u64_not(c.hi), a.hi));
            return Val128(lo, hi);
        }
        case 118u: {
            let lo = u64_or(u64_and(u64_not(c.lo), b.lo), u64_and(c.lo, a.lo));
            let hi = u64_or(u64_and(u64_not(c.hi), b.hi), u64_and(c.hi, a.hi));
            return Val128(lo, hi);
        }
        case 119u: {
            return Val128(vec_op_words(a.lo, u64_zero(), 10u, imm32), vec_op_words(a.hi, u64_zero(), 10u, imm32));
        }
        case 120u: {
            return Val128(vec_op_words(a.lo, u64_zero(), 11u, imm32), vec_op_words(a.hi, u64_zero(), 11u, imm32));
        }
        case 121u: {
            return Val128(vec_op_words(a.lo, u64_zero(), 12u, imm32), vec_op_words(a.hi, u64_zero(), 12u, imm32));
        }
        case 122u: {
            let s = imm32 & 63u;
            return Val128(u64_shl(a.lo, s), u64_shl(a.hi, s));
        }
        case 123u: {
            return Val128(vec_op_bytes(a.lo, u64_zero(), 7u), vec_op_bytes(a.hi, u64_zero(), 7u));
        }
        case 124u: {
            var sum = 0u;
            sum = sum + sum_bytes64(a.lo);
            sum = sum + sum_bytes64(a.hi);
            return Val128(U64(sum & 0xFFu, 0u), u64_zero());
        }
        case 125u: {
            let sum = a.lo.lo + a.lo.hi + a.hi.lo + a.hi.hi;
            return Val128(U64(sum, 0u), u64_zero());
        }
        case 126u: {
            return Val128(u64_xor(u64_xor(a.lo, b.lo), c.lo), u64_xor(u64_xor(a.hi, b.hi), c.hi));
        }
        case 127u: {
            var acc_lo = u64_zero();
            var acc_hi = u64_zero();
            for (var bit: u32 = 0u; bit < 64u; bit = bit + 1u) {
                if (u64_bit(b.lo, bit) != 0u) {
                    acc_lo = u64_xor(acc_lo, u64_shl(a.lo, bit));
                    if (bit > 0u) {
                        acc_hi = u64_xor(acc_hi, u64_shr(a.lo, 64u - bit));
                    }
                }
            }
            return Val128(acc_lo, acc_hi);
        }
        default: { return Val128(u64_zero(), u64_zero()); }
    }
}

fn sum_bytes64(x: U64) -> u32 {
    var s = 0u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let sh = i * 8u;
        s = s + ((x.lo >> sh) & 0xFFu);
        s = s + ((x.hi >> sh) & 0xFFu);
    }
    return s;
}

// ============================================================================
// Scalar super-op evaluator (ops 0..=86 + 128)
// ============================================================================

fn eval_scalar_core(inst: SuperInst, ra: U64, rb: U64, rc: U64, bits: u32, sm: u32, mask: U64) -> U64 {
    let op = inst.word0 & 0xFFu;
    var imm = u64_zero();
    if (op == 128u) {
        imm = u64_and(super_const_lo(inst.imm & 7u), mask);
    } else {
        imm = u64_and(u64_sext_u32(inst.imm), mask);
    }

    var res = u64_zero();
    switch (op) {
        case 0u: { res = u64_zero(); }
        case 1u, 128u: { res = imm; }
        case 2u: { res = ra; }
        case 4u: { res = u64_add(ra, rb); }
        case 5u: { res = u64_sub(ra, rb); }
        case 6u: { res = u64_mul_low(ra, rb); }
        case 7u: { res = u64_add(rc, u64_mul_low(ra, rb)); }
        case 8u: { res = u64_sub(rc, u64_mul_low(ra, rb)); }
        case 9u: {
            if (bits == 64u) {
                res = u64_mul_hi_signed(ra, rb);
            } else {
                res = u64_sar(u64_mul_low(u64_sext(ra, bits), u64_sext(rb, bits)), bits);
            }
        }
        case 10u: {
            if (bits == 64u) {
                res = u64_mul_hi(ra, rb);
            } else {
                res = u64_shr(u64_mul_low(ra, rb), bits);
            }
        }
        case 11u: {
            let qr = u64_divmod(ra, rb);
            if (u64_eq(rb, u64_zero())) { res = u64_zero(); } else { res = qr.q; }
        }
        case 12u: { res = u64_signed_div_width(ra, rb, bits); }
        case 13u: {
            if (u64_eq(rb, u64_zero())) { res = ra; } else { res = u64_divmod(ra, rb).r; }
        }
        case 14u: { res = u64_signed_rem_width(ra, rb, bits); }
        case 15u: { res = u64_sub(u64_zero(), ra); }
        case 16u: {
            let sa = u64_sext(ra, bits);
            res = half_abs_signed(sa);
        }
        case 17u: { res = u64_and(ra, rb); }
        case 18u: { res = u64_or(ra, rb); }
        case 19u: { res = u64_xor(ra, rb); }
        case 20u: { res = u64_not(ra); }
        case 21u: { res = u64_and(ra, u64_not(rb)); }
        case 22u: { res = u64_or(ra, u64_not(rb)); }
        case 23u: { res = u64_xor(ra, u64_not(rb)); }
        case 24u: { res = u64_shl(ra, rb.lo & sm); }
        case 25u: { res = u64_shr(ra, rb.lo & sm); }
        case 26u: { res = u64_sar(u64_sext(ra, bits), rb.lo & sm); }
        case 27u: {
            let s = rb.lo & sm;
            if (s == 0u) { res = ra; }
            else { res = u64_or(u64_shr(ra, s), u64_shl(ra, bits - s)); }
        }
        case 28u: {
            let s = inst.imm & sm;
            if (s == 0u) { res = rb; }
            else { res = u64_or(u64_shr(rb, s), u64_shl(ra, bits - s)); }
        }
        case 29u: { res = u64_add(ra, imm); }
        case 30u: { res = u64_sub(ra, imm); }
        case 31u: { res = u64_and(ra, imm); }
        case 32u: { res = u64_or(ra, imm); }
        case 33u: { res = u64_xor(ra, imm); }
        case 34u: { res = u64_shl(ra, inst.imm & sm); }
        case 35u: { res = u64_shr(ra, inst.imm & sm); }
        case 36u: { res = u64_sar(u64_sext(ra, bits), inst.imm & sm); }
        case 37u: {
            let s = inst.imm & sm;
            if (s == 0u) { res = ra; }
            else { res = u64_or(u64_shr(ra, s), u64_shl(ra, bits - s)); }
        }
        case 38u: { res = u64_add(ra, u64_shl(rb, inst.imm & sm)); }
        case 39u: { res = u64_add(ra, u64_shr(rb, inst.imm & sm)); }
        case 40u: { res = u64_add(ra, u64_sar(u64_sext(rb, bits), inst.imm & sm)); }
        case 41u: { res = u64_sub(ra, u64_shl(rb, inst.imm & sm)); }
        case 42u: { res = u64_sub(ra, u64_shr(rb, inst.imm & sm)); }
        case 43u: { res = u64_sub(ra, u64_sar(u64_sext(rb, bits), inst.imm & sm)); }
        case 44u: { res = u64_and(ra, u64_shl(rb, inst.imm & sm)); }
        case 45u: { res = u64_and(ra, u64_shr(rb, inst.imm & sm)); }
        case 46u: { res = u64_and(ra, u64_sar(u64_sext(rb, bits), inst.imm & sm)); }
        case 47u: { res = u64_or(ra, u64_shl(rb, inst.imm & sm)); }
        case 48u: { res = u64_or(ra, u64_shr(rb, inst.imm & sm)); }
        case 49u: { res = u64_or(ra, u64_sar(u64_sext(rb, bits), inst.imm & sm)); }
        case 50u: { res = u64_xor(ra, u64_shl(rb, inst.imm & sm)); }
        case 51u: { res = u64_xor(ra, u64_shr(rb, inst.imm & sm)); }
        case 52u: { res = u64_xor(ra, u64_sar(u64_sext(rb, bits), inst.imm & sm)); }
        case 53u: {
            if (u64_eq(ra, u64_zero())) { res = u64_from32(bits); }
            else { res = u64_from32(u64_clz(ra) - (64u - bits)); }
        }
        case 54u: {
            let sign = u64_bit(ra, bits - 1u);
            var norm = ra;
            if (sign == 1u) { norm = u64_and(u64_not(ra), mask); }
            if (u64_eq(norm, u64_zero())) { res = u64_from32(bits - 1u); }
            else { res = u64_from32(u64_clz(norm) - (64u - bits) - 1u); }
        }
        case 55u: {
            if (u64_eq(ra, u64_zero())) { res = u64_from32(bits); }
            else { res = u64_from32(u64_ctz(ra)); }
        }
        case 56u: { res = u64_shr(u64_reverse_bits(ra), 64u - bits); }
        case 57u: { res = u64_from32(u64_popcount(ra)); }
        case 58u: { res = rev16_lanes(ra, bits); }
        case 59u: { res = rev32_lanes(ra, bits); }
        case 60u: { res = rev64_bytes(ra, bits); }
        case 61u: {
            let lsb = min(inst.imm & 63u, bits - 1u);
            let fw = clamp_u32((inst.imm >> 8u) & 63u, 1u, bits - lsb);
            let fmask = u64_low_mask(fw);
            res = u64_and(u64_shr(ra, lsb), fmask);
        }
        case 62u: {
            let lsb = min(inst.imm & 63u, bits - 1u);
            let fw = clamp_u32((inst.imm >> 8u) & 63u, 1u, bits - lsb);
            let sh = 64u - fw;
            res = u64_sar(u64_shl(u64_shr(ra, lsb), sh), sh);
        }
        case 63u: {
            let lsb = min(inst.imm & 63u, bits - 1u);
            let fw = clamp_u32((inst.imm >> 8u) & 63u, 1u, bits - lsb);
            let fmask = u64_low_mask(fw);
            let cleared = u64_and(ra, u64_not(u64_shl(fmask, lsb)));
            let inserted = u64_shl(u64_and(rb, fmask), lsb);
            res = u64_or(cleared, inserted);
        }
        case 64u: { res = u64_select(u64_zero(), u64_one(), u64_eq(ra, rb)); }
        case 65u: { res = u64_select(u64_zero(), u64_one(), u64_ne(ra, rb)); }
        case 66u: { res = u64_select(u64_zero(), u64_one(), u64_lt(ra, rb)); }
        case 67u: { res = u64_select(u64_zero(), u64_one(), u64_le(ra, rb)); }
        case 68u: {
            res = u64_select(u64_zero(), u64_one(), u64_slt(u64_sext(ra, bits), u64_sext(rb, bits)));
        }
        case 69u: {
            res = u64_select(u64_zero(), u64_one(), u64_sle(u64_sext(ra, bits), u64_sext(rb, bits)));
        }
        case 70u: { res = u64_select(u64_zero(), u64_one(), u64_eq(ra, u64_zero())); }
        case 71u: { res = u64_select(u64_zero(), u64_one(), !u64_is_neg(u64_sext(ra, bits))); }
        case 72u: { res = u64_select(rc, rb, u64_ne(ra, u64_zero())); }
        case 73u: { res = u64_select(u64_add(rc, u64_one()), rb, u64_ne(ra, u64_zero())); }
        case 74u: { res = u64_select(u64_not(rc), rb, u64_ne(ra, u64_zero())); }
        case 75u: { res = u64_select(u64_sub(u64_zero(), rc), rb, u64_ne(ra, u64_zero())); }
        case 76u: {
            res = u64_select(rb, ra, u64_sle(u64_sext(ra, bits), u64_sext(rb, bits)));
        }
        case 77u: {
            res = u64_select(rb, ra, u64_sge(u64_sext(ra, bits), u64_sext(rb, bits)));
        }
        case 78u: { res = u64_select(rb, ra, u64_lt(ra, rb)); }
        case 79u: { res = u64_select(rb, ra, u64_gt(ra, rb)); }
        case 80u: {
            let sum = u64_add(ra, rb);
            if (u64_lt(sum, ra) || u64_gt(sum, mask)) { res = mask; } else { res = sum; }
        }
        case 81u: {
            if (u64_gt(ra, rb)) { res = u64_sub(ra, rb); } else { res = u64_zero(); }
        }
        case 82u: {
            if (bits < 64u) {
                let sum = u64_add(u64_sext(ra, bits), u64_sext(rb, bits));
                let mn = u64_width_min_signed(bits);
                let mx = u64_not(mn);
                if (u64_slt(sum, mn)) { res = mn; }
                else if (u64_slt(mx, sum)) { res = mx; }
                else { res = sum; }
            } else {
                let sum = u64_add(ra, rb);
                let t = u64_and(u64_xor(ra, sum), u64_xor(rb, sum));
                if (u64_is_neg(t)) {
                    if (!u64_is_neg(ra)) { res = U64(0xFFFFFFFFu, 0x7FFFFFFFu); }
                    else { res = U64(0u, 0x80000000u); }
                } else { res = sum; }
            }
        }
        case 83u: {
            if (bits < 64u) {
                let diff = u64_sub(u64_sext(ra, bits), u64_sext(rb, bits));
                let mn = u64_width_min_signed(bits);
                let mx = u64_not(mn);
                if (u64_slt(diff, mn)) { res = mn; }
                else if (u64_slt(mx, diff)) { res = mx; }
                else { res = diff; }
            } else {
                let diff = u64_sub(ra, rb);
                let t = u64_and(u64_xor(ra, rb), u64_xor(ra, diff));
                if (u64_is_neg(t)) {
                    if (!u64_is_neg(ra)) { res = U64(0xFFFFFFFFu, 0x7FFFFFFFu); }
                    else { res = U64(0u, 0x80000000u); }
                } else { res = diff; }
            }
        }
        case 84u: {
            let fb = clamp_u32(inst.imm, 1u, bits);
            let sh = 64u - fb;
            res = u64_sar(u64_shl(ra, sh), sh);
        }
        case 85u, 86u: {
            let w = clamp_u32(inst.imm, 1u, bits);
            res = u64_and(ra, u64_low_mask(w));
        }
        default: { res = u64_zero(); }
    }
    return u64_and(res, mask);
}

fn eval_scalar_super(inst: SuperInst, max_regs: u32, bits: u32, sm: u32, mask: U64) -> U64 {
    let a = (inst.word0 >> 8u) & 0xFFu;
    let b = (inst.word0 >> 16u) & 0xFFu;
    let c = (inst.word0 >> 24u) & 0xFFu;
    var ra = u64_zero();
    var rb = u64_zero();
    var rc = u64_zero();
    if (a < max_regs) { ra = sregs[a]; }
    if (b < max_regs) { rb = sregs[b]; }
    if (c < max_regs) { rc = sregs[c]; }
    return eval_scalar_core(inst, ra, rb, rc, bits, sm, mask);
}

fn mask_val(v: Val128, is_vec: bool, mask: U64) -> Val128 {
    if (is_vec) { return v; }
    return Val128(u64_and(v.lo, mask), u64_zero());
}

fn eval_super_one(inst: SuperInst) -> Val128 {
    let op = inst.word0 & 0xFFu;
    let a = (inst.word0 >> 8u) & 0xFFu;
    let b = (inst.word0 >> 16u) & 0xFFu;
    let c = (inst.word0 >> 24u) & 0xFFu;
    let is_vec = vecs_word(0u) == 4u;
    let mask = super_mask();
    var va = Val128(u64_zero(), u64_zero());
    var vb = Val128(u64_zero(), u64_zero());
    var vc = Val128(u64_zero(), u64_zero());
    if (a < 32u) { va = mask_val(vregs[a], is_vec, mask); }
    if (b < 32u) { vb = mask_val(vregs[b], is_vec, mask); }
    if (c < 32u) { vc = mask_val(vregs[c], is_vec, mask); }

    if (op == 3u || op == 129u || (op >= 87u && op <= 127u)) {
        return eval_neon_super(op, va, vb, vc, inst.imm);
    }
    if (op == 2u) { return va; }
    let bits = min(vecs_word(1u), 64u);
    let sm = bits - 1u;
    let ra = u64_and(va.lo, mask);
    let rb = u64_and(vb.lo, mask);
    let rc = u64_and(vc.lo, mask);
    return Val128(eval_scalar_core(inst, ra, rb, rc, bits, sm, mask), u64_zero());
}

// ============================================================================
// Fingerprint mixing helpers
// ============================================================================

fn mix64_fp(x_in: U64) -> U64 {
    var x = x_in;
    x = u64_xor(x, u64_shr(x, 30u));
    x = u64_mul_low(x, U64(0x1CE4E5B9u, 0xBF58476Du));
    x = u64_xor(x, u64_shr(x, 27u));
    x = u64_mul_low(x, U64(0x133111EBu, 0x94D049BBu));
    return u64_xor(x, u64_shr(x, 31u));
}

fn rotl64_fp(x: U64, r: u32) -> U64 {
    return u64_rotl(x, r);
}
