// --- Pure-Integer 128-bit Exact Decimal -> IEEE-754 f64 Bits Converter (Zero `double` in MSL!) ---
// 18-entry binary-exponentiation table of 128-bit normalized 5^(+/- 2^k), k = 0..8:
// value = ((hi * 2^64 + lo) / 2^127) * 2^e, with bit 63 of `hi` always 1.
constant ulong LEX_POW5_POS_HI[9] = {
    0xa000000000000000UL, 0xc800000000000000UL, 0x9c40000000000000UL,
    0xbebc200000000000UL, 0x8e1bc9bf04000000UL, 0x9dc5ada82b70b59dUL,
    0xc2781f49ffcfa6d5UL, 0x93ba47c980e98cdfUL, 0xaa7eebfb9df9de8dUL
};
constant ulong LEX_POW5_POS_LO[9] = {
    0x0000000000000000UL, 0x0000000000000000UL, 0x0000000000000000UL,
    0x0000000000000000UL, 0x0000000000000000UL, 0xf020000000000000UL,
    0x3cbf6b71c76b25fbUL, 0xc66f336c36b10137UL, 0xddbb901b98feeab8UL
};
constant int LEX_POW5_POS_E[9] = { 2, 4, 9, 18, 37, 74, 148, 297, 594 };

constant ulong LEX_POW5_NEG_HI[9] = {
    0xccccccccccccccccUL, 0xa3d70a3d70a3d70aUL, 0xd1b71758e219652bUL,
    0xabcc77118461cefcUL, 0xe69594bec44de15bUL, 0xcfb11ead453994baUL,
    0xa87fea27a539e9a5UL, 0xddd0467c64bce4a0UL, 0xc0314325637a1939UL
};
constant ulong LEX_POW5_NEG_LO[9] = {
    0xcccccccccccccccdUL, 0x3d70a3d70a3d70a4UL, 0xd3c36113404ea4a9UL,
    0xfdc20d2b36ba7c3dUL, 0x4c2ebe687989a9b4UL, 0x67de18eda5814af2UL,
    0x3f2398d747b36224UL, 0xac7cb3f6d05ddbdfUL, 0xfa911155fefb5309UL
};
constant int LEX_POW5_NEG_E[9] = { -3, -5, -10, -19, -38, -75, -149, -298, -595 };

inline void lex_mul128_norm(
    thread ulong& a_hi, thread ulong& a_lo, thread int& a_e,
    ulong b_hi, ulong b_lo, int b_e
) {
    ulong hh = mulhi(a_hi, b_hi);
    ulong hl = a_hi * b_hi;
    ulong m1 = mulhi(a_hi, b_lo);
    ulong m2 = mulhi(a_lo, b_hi);
    ulong s1 = hl + m1;
    ulong c1 = (s1 < hl) ? 1UL : 0UL;
    ulong s2 = s1 + m2;
    ulong c2 = (s2 < s1) ? 1UL : 0UL;
    hh = hh + c1 + c2;
    int e = a_e + b_e + 1;
    if ((hh >> 63) == 0UL) {
        hh = (hh << 1) | (s2 >> 63);
        s2 = s2 << 1;
        e -= 1;
    }
    a_hi = hh;
    a_lo = s2;
    a_e = e;
}

__attribute__((noinline))
static ulong lex_dec_to_f64_bits(ulong mant, int exp10) {
    if (mant == 0UL) return 0UL;
    if (exp10 > 309) return 0x7FF0000000000000UL;
    if (exp10 < -342) return 0UL;

    int pow5_exp = exp10;
    int bin_exp = exp10;
    for (uint i = 0u; i < 28u && pow5_exp < 0 && (mant % 5UL) == 0UL; i++) {
        mant /= 5UL;
        pow5_exp += 1;
    }

    uint lz = uint(clz(mant));
    ulong m_hi = mant << lz;
    int m_e = 63 - int(lz) + bin_exp;

    ulong acc_hi = 1UL << 63;
    ulong acc_lo = 0UL;
    int acc_e = 0;
    if (pow5_exp > 0) {
        uint q = uint(pow5_exp);
        for (uint bit = 0u; bit < 9u; bit++) {
            if (((q >> bit) & 1u) != 0u) {
                lex_mul128_norm(acc_hi, acc_lo, acc_e, LEX_POW5_POS_HI[bit], LEX_POW5_POS_LO[bit], LEX_POW5_POS_E[bit]);
            }
        }
    } else if (pow5_exp < 0) {
        uint q = uint(-pow5_exp);
        for (uint bit = 0u; bit < 9u; bit++) {
            if (((q >> bit) & 1u) != 0u) {
                lex_mul128_norm(acc_hi, acc_lo, acc_e, LEX_POW5_NEG_HI[bit], LEX_POW5_NEG_LO[bit], LEX_POW5_NEG_E[bit]);
            }
        }
    }

    ulong res_hi = m_hi;
    ulong res_lo = 0UL;
    int res_e = m_e;
    lex_mul128_norm(res_hi, res_lo, res_e, acc_hi, acc_lo, acc_e);

    int ieee_exp = res_e + 1023;
    if (ieee_exp >= 2047) return 0x7FF0000000000000UL;
    if (ieee_exp <= 0) {
        int shift = 1 - ieee_exp;
        if (shift > 53) return 0UL;
        uint total_shift = uint(11 + shift); // 12..64
        ulong sig = 0UL;
        ulong rem = 0UL;
        ulong half_point = 0UL;
        if (total_shift == 64u) {
            sig = 0UL;
            rem = res_hi;
            half_point = 1UL << 63;
        } else {
            sig = res_hi >> total_shift;
            rem = res_hi & ((1UL << total_shift) - 1UL);
            half_point = 1UL << (total_shift - 1u);
        }
        if (rem > half_point || (rem == half_point && (res_lo != 0UL || (sig & 1UL) != 0UL))) {
            sig += 1UL;
        }
        return sig;
    }

    ulong sig = res_hi >> 11;
    ulong rem = res_hi & 0x7FFUL;
    if (rem > 0x400UL || (rem == 0x400UL && (res_lo != 0UL || (sig & 1UL) != 0UL))) {
        sig += 1UL;
        if (sig == (1UL << 53)) {
            sig >>= 1;
            ieee_exp += 1;
            if (ieee_exp >= 2047) return 0x7FF0000000000000UL;
        }
    }
    return (ulong(ieee_exp) << 52) | (sig & ((1UL << 52) - 1UL));
}

// Fast numeric/float literal end scanner (guaranteed 1:1 length parity with `scan_and_parse_num`).
inline uint scan_num_end(device const uchar* src, uint p, uint src_len) {
    uchar c0 = src[p];
    uint q = p + 1u;
    if (c0 == '0' && q < src_len) {
        uchar c1 = src[q];
        if (c1 == 'x' || c1 == 'X' || c1 == 'b' || c1 == 'B' || c1 == 'o' || c1 == 'O') {
            q++;
            while (q < src_len && (CHAR_CLASS[src[q]] & 0xFEu) == 2u) q++;
            return q;
        }
    }
    while (q < src_len && ((src[q] >= '0' && src[q] <= '9') || src[q] == '_')) q++;
    bool after_single_dot = (p > 0u && src[p - 1u] == '.') && !(p >= 2u && src[p - 2u] == '.');
    if (!after_single_dot && q + 1u < src_len && src[q] == '.' && src[q + 1u] >= '0' && src[q + 1u] <= '9') {
        q += 2u;
        while (q < src_len && ((src[q] >= '0' && src[q] <= '9') || src[q] == '_')) q++;
    }
    if (q < src_len && (src[q] == 'e' || src[q] == 'E')) {
        uint epos = q + 1u;
        if (epos < src_len && (src[epos] == '+' || src[epos] == '-')) epos++;
        if (epos < src_len && src[epos] >= '0' && src[epos] <= '9') {
            q = epos + 1u;
            while (q < src_len && ((src[q] >= '0' && src[q] <= '9') || src[q] == '_')) q++;
        }
    }
    while (q < src_len && (CHAR_CLASS[src[q]] & 0xFEu) == 2u) q++;
    return q;
}

inline uint lex_classify_int_suffix(device const uchar* src, uint s, uint end) {
    uint slen = end - s;
    if (slen == 2u && src[s] == 'u' && src[s + 1u] == '8') return TOK_INT_U8;
    if (slen == 3u) {
        if (src[s] == 'u' && src[s + 1u] == '6' && src[s + 2u] == '4') return TOK_INT_U64;
        if (src[s] == 'u' && src[s + 1u] == '3' && src[s + 2u] == '2') return TOK_INT_U32;
        if (src[s] == 'i' && src[s + 1u] == '3' && src[s + 2u] == '2') return TOK_INT_I32;
    }
    if (slen == 5u && src[s] == 'u' && src[s + 1u] == 's' && src[s + 2u] == 'i' &&
        src[s + 3u] == 'z' && src[s + 4u] == 'e') return TOK_INT_U64;
    return TOK_INT;
}

// Single-pass fused integer OR IEEE-754 f64 literal scanner + parser.
// Sets `out_kind` to `TOK_INT` (or `TOK_INT_*`) / `TOK_FLOAT` and `out_val` to the 64-bit bits.
inline uint scan_and_parse_num(
    device const uchar* src,
    uint p,
    uint src_len,
    uchar c0,
    thread uint& out_kind,
    thread ulong& out_val
) {
    uint q = p + 1u;
    // Fast radix path: 0x / 0b / 0o are always integers
    if (c0 == '0' && q < src_len) {
        uchar c1 = src[q];
        uint base = 0u;
        if (c1 == 'x' || c1 == 'X') base = 16u;
        else if (c1 == 'b' || c1 == 'B') base = 2u;
        else if (c1 == 'o' || c1 == 'O') base = 8u;
        if (base != 0u) {
            q++;
            ulong val = 0UL;
            bool parsing = true;
            uint suf_start = 0xFFFFFFFFu;
            while (q < src_len && (CHAR_CLASS[src[q]] & 0xFEu) == 2u) {
                uchar cq = src[q];
                if (parsing && cq != '_') {
                    uint d = 99u;
                    if (cq >= '0' && cq <= '9') d = uint(cq - '0');
                    else if (base == 16u && cq >= 'a' && cq <= 'f') d = uint(cq - 'a') + 10u;
                    else if (base == 16u && cq >= 'A' && cq <= 'F') d = uint(cq - 'A') + 10u;
                    if (d < base) {
                        val = val * ulong(base) + ulong(d);
                    } else {
                        parsing = false;
                        suf_start = q;
                    }
                }
                q++;
            }
            out_kind = (suf_start != 0xFFFFFFFFu) ? lex_classify_int_suffix(src, suf_start, q) : TOK_INT;
            out_val = val;
            return q;
        }
    }

    // Decimal integer or float
    ulong int_val = ulong(c0 - '0');
    ulong mant = ulong(c0 - '0');
    uint sig_digits = (c0 != '0') ? 1u : 0u;
    int exp10 = 0;

    while (q < src_len) {
        uchar cq = src[q];
        if (cq >= '0' && cq <= '9') {
            ulong d = ulong(cq - '0');
            int_val = int_val * 10UL + d;
            if (sig_digits > 0u || d != 0UL) {
                if (sig_digits < 19u) {
                    mant = mant * 10UL + d;
                    sig_digits++;
                } else {
                    exp10 += 1;
                }
            }
            q++;
        } else if (cq == '_') {
            q++;
        } else {
            break;
        }
    }

    bool is_float = false;
    // Fractional part: `.` followed by ASCII digit (never consumes `0..10`, `5.abs()`, or nested tuple index `a.1.0`)
    bool after_single_dot = (p > 0u && src[p - 1u] == '.') && !(p >= 2u && src[p - 2u] == '.');
    if (!after_single_dot && q + 1u < src_len && src[q] == '.' && src[q + 1u] >= '0' && src[q + 1u] <= '9') {
        is_float = true;
        q++;
        while (q < src_len) {
            uchar cq = src[q];
            if (cq >= '0' && cq <= '9') {
                ulong d = ulong(cq - '0');
                if (sig_digits == 0u && d == 0UL) {
                    exp10 -= 1;
                } else if (sig_digits < 19u) {
                    mant = mant * 10UL + d;
                    sig_digits++;
                    exp10 -= 1;
                }
                q++;
            } else if (cq == '_') {
                q++;
            } else {
                break;
            }
        }
    }

    // Exponent part: `e`/`E` followed by optional `+`/`-` and at least one digit
    if (q < src_len && (src[q] == 'e' || src[q] == 'E')) {
        uint epos = q + 1u;
        bool neg_exp = false;
        if (epos < src_len && (src[epos] == '+' || src[epos] == '-')) {
            neg_exp = (src[epos] == '-');
            epos++;
        }
        if (epos < src_len && src[epos] >= '0' && src[epos] <= '9') {
            is_float = true;
            int eacc = 0;
            q = epos;
            while (q < src_len) {
                uchar cq = src[q];
                if (cq >= '0' && cq <= '9') {
                    if (eacc < 10000) eacc = eacc * 10 + int(cq - '0');
                    q++;
                } else if (cq == '_') {
                    q++;
                } else {
                    break;
                }
            }
            exp10 += neg_exp ? -eacc : eacc;
        }
    }

    // Optional type suffix (`f64`, `f32`, `u64`, `i64`, `usize`, etc.)
    uint suf_start = q;
    while (q < src_len && (CHAR_CLASS[src[q]] & 0xFEu) == 2u) {
        q++;
    }
    if (!is_float && q > suf_start && src[suf_start] == 'f' && (q - suf_start) == 3u) {
        if ((src[suf_start + 1u] == '6' && src[suf_start + 2u] == '4') ||
            (src[suf_start + 1u] == '3' && src[suf_start + 2u] == '2')) {
            is_float = true;
        }
    }

    if (is_float) {
        out_kind = TOK_FLOAT;
        out_val = lex_dec_to_f64_bits(mant, exp10);
    } else {
        out_kind = (q > suf_start) ? lex_classify_int_suffix(src, suf_start, q) : TOK_INT;
        out_val = int_val;
    }
    return q;
}

inline uint scan_string_end(device const uchar* src, uint start, uint src_len) {
    uint q = start + 1u;
    while (q < src_len) {
        uchar sc = src[q];
        if (sc == '\\' && q + 1u < src_len) {
            q += 2u;
        } else if (sc == '"') {
            q++;
            break;
        } else {
            q++;
        }
    }
    return q;
}

inline uint scan_string_end_fast(
    device const uchar* src,
    device const uint*  src_words,
    uint start,
    uint src_len
) {
    uint q = start + 1u;
    while (q < src_len) {
        if ((q & 3u) == 0u && q + 4u <= src_len) {
            uint w = src_words[q >> 2];
            if ((swar_has_zero_byte(w ^ 0x22222222u) | swar_has_zero_byte(w ^ 0x5C5C5C5Cu)) == 0u) {
                q += 4u;
                continue;
            }
        }
        uchar sc = src[q];
        if (sc == '\\' && q + 1u < src_len) {
            q += 2u;
        } else if (sc == '"') {
            q++;
            break;
        } else {
            q++;
        }
    }
    return q;
}

// Synchronizes chunk start cursor and DFA state across chunk boundaries (64B or 256B chunks;
// requires `start >= 64` whenever `cid > 0`).
// Strictly forward-striding loops only (Apple M5 AGX LLVM safe).
// Returns uint2(synced_p, synced_st).
inline uint2 lex_sync_start(device const uchar* src, uint src_len, uint cid, uint start, uint end, uint st) {
    uint p = start;
    if (cid > 0u && p < end) {
        if (st == ST_NORM || st == ST_NORM_SLASH) {
            // 1. Check if a char literal ('x', '\xHH', '\u{...}', UTF-8) could straddle `start`.
            // Necessary condition: '\'' in [start-11, start-1] AND '\'' in [start, start+10].
            // Runs in ~0 cycles on >99.9% of chunks where no apostrophe sits near `start`.
            bool tick_before = false;
            uint back_base = start - 11u;
            for (uint d = 0u; d < 11u; d++) {
                if (src[back_base + d] == '\'') tick_before = true;
            }
            bool tick_after = false;
            for (uint d = 0u; d < 11u && start + d < src_len; d++) {
                if (src[start + d] == '\'') tick_after = true;
            }
            if (tick_before && tick_after) {
                // Strictly forward scan over [start - 64, start) to locate the last guaranteed
                // outside-char-literal sync point, then replay char-literal matching forward.
                uint win = start - 64u;
                uint safe = win;
                uchar prev_c = src[win];
                if (prev_c == '\n') {
                    safe = win + 1u;
                }
                for (uint i = 1u; i < 64u; i++) {
                    uchar ci = src[win + i];
                    uchar next_c = (win + i + 1u < src_len) ? src[win + i + 1u] : 0;
                    if (ci == '\n' ||
                        ((ci == '"' || ci == ';' || ci == ',' || ci == ' ') &&
                         prev_c != '\'' && prev_c != '\\' && next_c != '\'')) {
                        safe = win + i + 1u;
                    }
                    prev_c = ci;
                }
                uint k = safe;
                for (uint step = 0u; step < 64u; step++) {
                    if (k >= start) break;
                    if (src[k] == '\'') {
                        k += match_char_len(src, k, src_len);
                    } else {
                        k++;
                    }
                }
                if (k > p) {
                    return uint2(k, ST_NORM);
                }
            }
        }

        if (st == ST_NORM_SLASH) {
            uchar c = src[p];
            if (c == '/') {
                p++;
                st = ST_LINE_CMT;
            } else if (c == '*') {
                p++;
                st = ST_B1;
            } else if (c == '=') {
                p++;
                st = ST_NORM;
            } else {
                st = ST_NORM;
            }
        } else if (st == ST_NORM) {
            uchar prev = src[start - 1u];
            uchar cur = src[p];
            bool prev_nf = is_ident_cont(prev) || prev == '.' || prev == '+' || prev == '-';
            bool cur_nf = is_ident_cont(cur) || cur == '.' || cur == '+' || cur == '-';
            if (prev_nf && cur_nf) {
                // `cid > 0` implies `start >= 64 >= 48`. Scan forward over the 48 bytes before
                // `start` to locate the contiguous ident/number/float/op run, then replay forward.
                uint win = start - 48u;
                uint run_start = start;
                for (uint i = 0u; i < 48u; i++) {
                    uchar ci = src[win + i];
                    if (is_ident_cont(ci) || ci == '.' || ci == '+' || ci == '-') {
                        if (run_start == start) run_start = win + i;
                    } else {
                        run_start = start;
                    }
                }
                if (run_start == win && is_ident_cont(prev) && is_ident_cont(cur)) {
                    // Long (>48 byte) identifier split across chunk boundary
                    uint q = p;
                    while (q < end && is_ident_cont(src[q])) {
                        q++;
                    }
                    p = q;
                } else {
                    uint k = run_start;
                    for (uint step = 0u; step < 48u; step++) {
                        if (k >= start) break;
                        uchar ck = src[k];
                        if (is_digit(ck)) {
                            k = scan_num_end(src, k, src_len);
                        } else if (is_ident_cont(ck)) {
                            k = scan_ident_end(src, k, src_len);
                        } else {
                            uint packed = match_op_packed(src, k, src_len);
                            k += (packed & 0xFFu);
                        }
                    }
                    if (k > p) {
                        p = k;
                    }
                }
            } else if (prev == 'b' && cur == '\'' && !is_ident_cont(src[start - 2u])) {
                uint clen = match_char_len(src, p, src_len);
                if (clen >= 3u) {
                    p += clen;
                }
            } else if (prev == 'b' && cur == '"' && !is_ident_cont(src[start - 2u])) {
                p = scan_string_end(src, p, src_len);
            } else if (is_op_char(prev) && is_op_char(cur)) {
                // `cid > 0` implies `start >= 64 >= 32`. Scan forward over the 32 bytes before
                // `start` to locate the beginning of the contiguous operator run, then replay.
                uint win = start - 32u;
                uint run_start = start;
                for (uint i = 0u; i < 32u; i++) {
                    if (is_op_char(src[win + i])) {
                        if (run_start == start) run_start = win + i;
                    } else {
                        run_start = start;
                    }
                }
                // Handle `/=` immediately preceding an operator (e.g. `a/==b`):
                // if `src[run_start - 1] == '/'` and not `*/`, then `/=` already consumed `=`.
                if (run_start < start && src[run_start] == '=' &&
                    src[run_start - 1u] == '/' && src[run_start - 2u] != '*') {
                    run_start++;
                }
                uint k = run_start;
                for (uint step = 0u; step < 32u; step++) {
                    if (k >= start) break;
                    uint packed = match_op_packed(src, k, src_len);
                    k += (packed & 0xFFu);
                }
                if (k > p) {
                    p = k;
                }
            }
        }
    }
    return uint2(p, st);
}

