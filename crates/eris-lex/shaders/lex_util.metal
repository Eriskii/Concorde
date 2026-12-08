// Byte access, UTF-8 decoding and character classes shared by the lexer kernels.
// Requires token_defs.h in front of it.

#include <metal_stdlib>
using namespace metal;

// Unicode class table layout (see build.rs): u16 index[0x110000 >> 6], then 64-byte blocks, one byte per code
// point: bit 0 XID_Start, bit 1 XID_Continue, bit 2 emoji.
constant uint UT_BLOCKS = (0x110000u >> 6) * 2u;

// Everything a scan needs to read one file's bytes. `fe` is the end of the file (EOF), `ce` the end of the chunk
// being lexed (`ce == fe` for the last chunk of a file, otherwise just after a newline).
struct Src {
    device const uchar* b;
    device const uchar* ut;
    uint fe;
    uint ce;
};

// Byte at `i`, or 0 at and after EOF (rustc_lexer's EOF_CHAR).
inline uint rd(thread const Src& s, uint i) { return i < s.fe ? uint(s.b[i]) : 0u; }

__attribute__((noinline)) uint ucls(thread const Src& s, uint cp) {
    uint hi = cp >> 6;
    uint idx = uint(s.ut[hi * 2u]) | (uint(s.ut[hi * 2u + 1u]) << 8);
    return uint(s.ut[UT_BLOCKS + idx * 64u + (cp & 63u)]);
}

// Code point and byte length of the character at `i` (i < fe). Malformed UTF-8 decodes as U+FFFD, length 1.
__attribute__((noinline)) uint2 dec(thread const Src& s, uint i) {
    uint b0 = uint(s.b[i]);
    if (b0 < 0x80u) return uint2(b0, 1u);
    uint n = b0 >= 0xF0u ? 3u : (b0 >= 0xE0u ? 2u : 1u);
    if (b0 < 0xC2u || b0 > 0xF4u || i + n >= s.fe) return uint2(0xFFFDu, 1u);
    uint cp = n == 1u ? (b0 & 0x1Fu) : (n == 2u ? (b0 & 0x0Fu) : (b0 & 0x07u));
    for (uint k = 1u; k <= n; k++) {
        uint c = uint(s.b[i + k]);
        if ((c & 0xC0u) != 0x80u) return uint2(0xFFFDu, 1u);
        cp = (cp << 6) | (c & 0x3Fu);
    }
    if (cp > 0x10FFFFu) return uint2(0xFFFDu, 1u);
    return uint2(cp, n + 1u);
}

inline bool id_start_ascii(uint c) { return ((c | 32u) - 97u) < 26u || c == 95u; }
inline bool id_cont_ascii(uint c) { return id_start_ascii(c) || (c - 48u) < 10u; }
inline bool is_digit(uint c) { return (c - 48u) < 10u; }
inline bool ws_ascii(uint c) { return c == 32u || (c - 9u) < 5u; }
inline bool ws_cp(uint cp) { return cp == 0x85u || cp == 0x200Eu || cp == 0x200Fu || cp == 0x2028u || cp == 0x2029u; }

// Length in bytes of the character at `i`; 0 at EOF.
__attribute__((noinline)) uint clen(thread const Src& s, uint i) {
    if (i >= s.fe) return 0u;
    return s.b[i] < 0x80u ? 1u : dec(s, i).y;
}

__attribute__((noinline)) bool id_start_at(thread const Src& s, uint i) {
    if (i >= s.fe) return false;
    uint c = uint(s.b[i]);
    if (c < 0x80u) return id_start_ascii(c);
    return (ucls(s, dec(s, i).x) & 1u) != 0u;
}

__attribute__((noinline)) bool emoji_at(thread const Src& s, uint i) {
    if (i >= s.fe || s.b[i] < 0x80u) return false;
    return (ucls(s, dec(s, i).x) & 4u) != 0u;
}

// Skips id_continue characters from `i`.
__attribute__((noinline)) uint eat_id_cont(thread const Src& s, uint i) {
    while (i < s.fe) {
        uint c = uint(s.b[i]);
        if (c < 0x80u) {
            if (!id_cont_ascii(c)) break;
            i++;
        } else {
            uint2 d = dec(s, i);
            if ((ucls(s, d.x) & 2u) == 0u) break;
            i += d.y;
        }
    }
    return i;
}

// rustc_lexer's `eat_identifier`: an id_start character and then id_continue characters, or nothing.
__attribute__((noinline)) uint eat_identifier(thread const Src& s, uint i) {
    if (!id_start_at(s, i)) return i;
    return eat_id_cont(s, i + clen(s, i));
}

// Skips id_continue, emoji or zero-width-joiner characters from `i` (rustc_lexer's `invalid_ident`).
__attribute__((noinline)) uint eat_id_or_emoji(thread const Src& s, uint i) {
    while (i < s.fe) {
        uint c = uint(s.b[i]);
        if (c < 0x80u) {
            if (!id_cont_ascii(c)) break;
            i++;
        } else {
            uint2 d = dec(s, i);
            if (d.x != 0x200Du && (ucls(s, d.x) & 6u) == 0u) break;
            i += d.y;
        }
    }
    return i;
}

// True if a token starting at `i` is a single-character punct: used for the JOINT flag.
inline bool punct_start(thread const Src& s, uint i) {
    if (i >= s.fe) return false;
    uint c = uint(s.b[i]);
    switch (c) {
        case ';': case ',': case '.': case '@': case '#': case '~': case '?': case ':': case '$': case '=':
        case '!': case '<': case '>': case '-': case '&': case '|': case '+': case '*': case '^': case '%':
            return true;
        case '/': {
            uint n = rd(s, i + 1u);
            return n != '/' && n != '*';
        }
        default:
            return false;
    }
}

// First index in [i, lim) holding byte `n1` or `n2`, or `lim`. Scans four bytes per step once word aligned; the
// flagged-byte mask of the "has zero byte" trick is exact for its lowest set bit.
inline uint find2(thread const Src& s, uint i, uint lim, uint n1, uint n2) {
    while (i < lim && (i & 3u) != 0u) {
        uint c = uint(s.b[i]);
        if (c == n1 || c == n2) return i;
        i++;
    }
    device const uint* w = reinterpret_cast<device const uint*>(s.b);
    uint m1 = n1 * 0x01010101u, m2 = n2 * 0x01010101u;
    while (i + 4u <= lim) {
        uint x = w[i >> 2];
        uint a = x ^ m1, b = x ^ m2;
        uint hit = ((a - 0x01010101u) & ~a & 0x80808080u) | ((b - 0x01010101u) & ~b & 0x80808080u);
        if (hit != 0u) return i + (ctz(hit) >> 3);
        i += 4u;
    }
    while (i < lim) {
        uint c = uint(s.b[i]);
        if (c == n1 || c == n2) return i;
        i++;
    }
    return lim;
}
