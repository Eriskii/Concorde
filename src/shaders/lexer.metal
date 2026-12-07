// Parallel chunked 16-state associative DFA Rust lexer.
//
// Supports BOTH:
//   - Ultra-fast 64B SWAR vectorized kernels: `lex_fast_dfa`, `lex_fast_count`, `lex_fast_emit`
//     (4x higher GPU thread parallelism, uint4 16B SWAR DFA skipping, SWAR whitespace/comment/string
//      skipping, constant-cache ASCII classification LUT, single-pass fused ident+FNV1a+packed kw)
//   - Backward-compatible 256B kernels: `lex_chunk_dfa`, `lex_chunk_count`, `lex_chunk_emit`
//     (full Rust token coverage matching `lex_fast_*` 1:1)
//
// Pass 1A (lex_*_dfa):   Compute exact 16-state transition map per chunk.
// Pass 1B (scan_dfa_*):  Associative prefix scan gives exact entry DFA state for every chunk.
// Pass 1C (lex_*_count): Count tokens starting inside each chunk (exact boundary continuity).
// Pass 1D (scan_u32_*):  Exclusive prefix sum gives exact output offset for each chunk.
// Pass 1E (lex_*_emit):  Emit dense flat tokens directly into global output (zero atomics).

constant uint FAST_LEX_CHUNK_SIZE = 64u;

constant ulong DFA_STEP_OTHER   = 0x00BBB88855533200UL;
constant ulong DFA_STEP_SLASH   = 0x008CC59906633221UL;
constant ulong DFA_STEP_STAR    = 0x00DBDABA78733250UL;
constant ulong DFA_STEP_QUOTE   = 0x00BBB88855530233UL;
constant ulong DFA_STEP_BSLASH  = 0x00BBB88855534200UL;
constant ulong DFA_STEP_NEWLINE = 0x00BBB88855533000UL;

// Character classes for 1-cycle constant-cache classification.
// Notice CC_ALPHA (2) and CC_DIGIT (3) share `(cls & 0xFEu) == 2u` for branchless `is_ident_cont`.
constant uchar CC_OTHER = 0u;
constant uchar CC_WS    = 1u;
constant uchar CC_ALPHA = 2u;
constant uchar CC_DIGIT = 3u;
constant uchar CC_OP    = 4u;
constant uchar CC_SLASH = 5u;
constant uchar CC_QUOTE = 6u;
constant uchar CC_TICK  = 7u;
constant uchar CC_PUNCT = 8u;

constant uchar CHAR_CLASS[256] = {
    // 0x00..0x0F (\t=0x09, \n=0x0A, \r=0x0D)
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0,
    // 0x10..0x1F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // 0x20..0x2F (' ' ! " # $ % & ' ( ) * + , - . /)
    1, 4, 6, 8, 0, 4, 4, 7, 8, 8, 4, 4, 8, 4, 4, 5,
    // 0x30..0x3F (0..9 : ; < = > ?)
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 8, 4, 4, 4, 8,
    // 0x40..0x4F (@ A..O)
    8, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    // 0x50..0x5F (P..Z [ \ ] ^ _)
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 8, 0, 8, 4, 2,
    // 0x60..0x6F (` a..o)
    0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    // 0x70..0x7F (p..z { | } ~ DEL)
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 8, 4, 8, 8, 0,
    // 0x80..0xFF (non-ASCII)
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

// Direct 1-cycle LUT for single-character punctuation tokens (all other bytes -> TOK_UNKNOWN=255).
constant uchar PUNCT_TOK[256] = {
    // 0x00..0x1F
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    // 0x20..0x2F: '#' (0x23)=87, '(' (0x28)=30, ')' (0x29)=31, ',' (0x2C)=36
    255, 255, 255,  87, 255, 255, 255, 255,  30,  31, 255, 255,  36, 255, 255, 255,
    // 0x30..0x3F: ';' (0x3B)=37, '?' (0x3F)=85
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,  37, 255, 255, 255,  85,
    // 0x40..0x4F: '@' (0x40)=86
     86, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    // 0x50..0x5F: '[' (0x5B)=34, ']' (0x5D)=35
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,  34, 255,  35, 255, 255,
    // 0x60..0x6F
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    // 0x70..0x7F: '{' (0x7B)=32, '}' (0x7D)=33, '~' (0x7E)=88
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,  32, 255,  33,  88, 255,
    // 0x80..0xFF
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
};

#define LEX_PACK4(a, b, c, d) (uint(uchar(a)) | (uint(uchar(b)) << 8) | (uint(uchar(c)) << 16) | (uint(uchar(d)) << 24))

// 32-bit native 16-state DFA composition (bit-for-bit identical to compose_dfa16 in common.metal,
// using 32-bit ALU lanes for the output halves to avoid 64-bit shift/OR overhead on Apple AGX).
inline ulong compose_dfa16_fast(ulong first, ulong second) {
    uint f_lo = uint(first);
    uint f_hi = uint(first >> 32);
    uint o_lo = 0u;
    for (uint s = 0u; s < 8u; s++) {
        uint mid = (f_lo >> (s * 4u)) & 0xFu;
        uint fin = uint((second >> (mid * 4u)) & 0xFUL);
        o_lo |= (fin << (s * 4u));
    }
    uint o_hi = 0u;
    for (uint s = 0u; s < 8u; s++) {
        uint mid = (f_hi >> (s * 4u)) & 0xFu;
        uint fin = uint((second >> (mid * 4u)) & 0xFUL);
        o_hi |= (fin << (s * 4u));
    }
    return ulong(o_lo) | (ulong(o_hi) << 32);
}

// SWAR zero-byte test: non-zero iff any byte of `x` is 0x00.
inline uint swar_has_zero_byte(uint x) {
    return (x - 0x01010101u) & (~x) & 0x80808080u;
}

// SWAR 4-byte special-byte test: non-zero iff any byte in `w` is '/', '*', '"', '\\', or '\n'.
inline uint swar_special_mask(uint w) {
    uint x0 = w ^ 0x2F2F2F2Fu; // '/'
    uint x1 = w ^ 0x2A2A2A2Au; // '*'
    uint x2 = w ^ 0x22222222u; // '"'
    uint x3 = w ^ 0x5C5C5C5Cu; // '\\'
    uint x4 = w ^ 0x0A0A0A0Au; // '\n'
    uint m = ((x0 - 0x01010101u) & ~x0)
           | ((x1 - 0x01010101u) & ~x1)
           | ((x2 - 0x01010101u) & ~x2)
           | ((x3 - 0x01010101u) & ~x3)
           | ((x4 - 0x01010101u) & ~x4);
    return m & 0x80808080u;
}

// Converged single-byte DFA step: avoids 6-way warp divergence on compose_dfa16_fast.
inline void dfa_apply_byte(thread ulong& map, thread bool& prev_other, uchar c) {
    ulong step = DFA_STEP_OTHER;
    bool is_spec = true;
    if (c == '/') step = DFA_STEP_SLASH;
    else if (c == '*') step = DFA_STEP_STAR;
    else if (c == '"') step = DFA_STEP_QUOTE;
    else if (c == '\\') step = DFA_STEP_BSLASH;
    else if (c == '\n') step = DFA_STEP_NEWLINE;
    else is_spec = false;

    if (is_spec || !prev_other) {
        map = compose_dfa16_fast(map, step);
        prev_other = !is_spec;
    }
}

// Apply 4 little-endian bytes of `w` to the chunk DFA map, skipping all 4 when `m == 0`.
inline void dfa_apply_word(thread ulong& map, thread bool& prev_other, uint w, uint m) {
    if (m == 0u) {
        if (!prev_other) {
            map = compose_dfa16_fast(map, DFA_STEP_OTHER);
            prev_other = true;
        }
        return;
    }
    dfa_apply_byte(map, prev_other, uchar(w & 0xFFu));
    dfa_apply_byte(map, prev_other, uchar((w >> 8) & 0xFFu));
    dfa_apply_byte(map, prev_other, uchar((w >> 16) & 0xFFu));
    dfa_apply_byte(map, prev_other, uchar(w >> 24));
}

inline uint dfa_step_fast(uint st, uchar c) {
    ulong m = DFA_STEP_OTHER;
    if (c == '/') m = DFA_STEP_SLASH;
    else if (c == '*') m = DFA_STEP_STAR;
    else if (c == '"') m = DFA_STEP_QUOTE;
    else if (c == '\\') m = DFA_STEP_BSLASH;
    else if (c == '\n') m = DFA_STEP_NEWLINE;
    return uint((m >> (st * 4u)) & 0xFUL);
}

inline bool is_ws(uchar c) {
    return CHAR_CLASS[c] == CC_WS;
}

inline bool is_alpha(uchar c) {
    return CHAR_CLASS[c] == CC_ALPHA;
}

inline bool is_digit(uchar c) {
    return CHAR_CLASS[c] == CC_DIGIT;
}

inline bool is_ident_cont(uchar c) {
    return (CHAR_CLASS[c] & 0xFEu) == 2u;
}

inline bool is_op_char(uchar c) {
    return CHAR_CLASS[c] == CC_OP;
}

// Zero-memory-load packed keyword classifier covering all 29 Rust keywords + standalone `_`.
inline uint classify_kw_packed(uint tlen, uint w0, uint w1) {
    if (tlen > 8u) return TOK_IDENT;
    switch (tlen) {
        case 1u:
            return (w0 == uint('_')) ? TOK_UNDERSCORE : TOK_IDENT;
        case 2u:
            switch (w0) {
                case LEX_PACK4('f', 'n', 0, 0): return TOK_KW_FN;
                case LEX_PACK4('i', 'f', 0, 0): return TOK_KW_IF;
                case LEX_PACK4('i', 'n', 0, 0): return TOK_KW_IN;
                case LEX_PACK4('a', 's', 0, 0): return TOK_KW_AS;
                default: return TOK_IDENT;
            }
        case 3u:
            switch (w0) {
                case LEX_PACK4('l', 'e', 't', 0): return TOK_KW_LET;
                case LEX_PACK4('m', 'u', 't', 0): return TOK_KW_MUT;
                case LEX_PACK4('p', 'u', 'b', 0): return TOK_KW_PUB;
                case LEX_PACK4('f', 'o', 'r', 0): return TOK_KW_FOR;
                case LEX_PACK4('m', 'o', 'd', 0): return TOK_KW_MOD;
                case LEX_PACK4('u', 's', 'e', 0): return TOK_KW_USE;
                case LEX_PACK4('r', 'e', 'f', 0): return TOK_KW_REF;
                default: return TOK_IDENT;
            }
        case 4u:
            switch (w0) {
                case LEX_PACK4('e', 'l', 's', 'e'): return TOK_KW_ELSE;
                case LEX_PACK4('l', 'o', 'o', 'p'): return TOK_KW_LOOP;
                case LEX_PACK4('t', 'r', 'u', 'e'): return TOK_KW_TRUE;
                case LEX_PACK4('e', 'n', 'u', 'm'): return TOK_KW_ENUM;
                case LEX_PACK4('i', 'm', 'p', 'l'): return TOK_KW_IMPL;
                case LEX_PACK4('s', 'e', 'l', 'f'): return TOK_KW_SELF_VAL;
                case LEX_PACK4('S', 'e', 'l', 'f'): return TOK_KW_SELF_TY;
                case LEX_PACK4('t', 'y', 'p', 'e'): return TOK_KW_TYPE;
                default: return TOK_IDENT;
            }
        case 5u:
            switch (w0) {
                case LEX_PACK4('w', 'h', 'i', 'l'): return (w1 == uint('e')) ? TOK_KW_WHILE : TOK_IDENT;
                case LEX_PACK4('b', 'r', 'e', 'a'): return (w1 == uint('k')) ? TOK_KW_BREAK : TOK_IDENT;
                case LEX_PACK4('f', 'a', 'l', 's'): return (w1 == uint('e')) ? TOK_KW_FALSE : TOK_IDENT;
                case LEX_PACK4('m', 'a', 't', 'c'): return (w1 == uint('h')) ? TOK_KW_MATCH : TOK_IDENT;
                case LEX_PACK4('t', 'r', 'a', 'i'): return (w1 == uint('t')) ? TOK_KW_TRAIT : TOK_IDENT;
                case LEX_PACK4('c', 'o', 'n', 's'): return (w1 == uint('t')) ? TOK_KW_CONST : TOK_IDENT;
                case LEX_PACK4('w', 'h', 'e', 'r'): return (w1 == uint('e')) ? TOK_KW_WHERE : TOK_IDENT;
                default: return TOK_IDENT;
            }
        case 6u:
            if (w0 == LEX_PACK4('r', 'e', 't', 'u') && w1 == LEX_PACK4('r', 'n', 0, 0)) return TOK_KW_RETURN;
            if (w0 == LEX_PACK4('s', 't', 'r', 'u') && w1 == LEX_PACK4('c', 't', 0, 0)) return TOK_KW_STRUCT;
            return TOK_IDENT;
        case 8u:
            if (w0 == LEX_PACK4('c', 'o', 'n', 't') && w1 == LEX_PACK4('i', 'n', 'u', 'e')) return TOK_KW_CONTINUE;
            return TOK_IDENT;
        default:
            return TOK_IDENT;
    }
}

#undef LEX_PACK4

// Returns packed `(tok_kind << 8) | tok_len` for an operator starting at `p`.
// Covers all CC_OP characters: + - * % & | ^ ! = < > : .
inline uint match_op_packed(device const uchar* src, uint p, uint src_len) {
    uint c0 = uint(src[p]);
    uchar c1 = (p + 1u < src_len) ? src[p + 1u] : 0;
    uchar c2 = (p + 2u < src_len) ? src[p + 2u] : 0;

    switch (c0) {
        case uint('+'):
            return (c1 == '=') ? ((TOK_PLUS_EQ << 8) | 2u) : ((TOK_PLUS << 8) | 1u);
        case uint('-'):
            if (c1 == '>') return (TOK_ARROW << 8) | 2u;
            if (c1 == '=') return (TOK_MINUS_EQ << 8) | 2u;
            return (TOK_MINUS << 8) | 1u;
        case uint('*'):
            return (c1 == '=') ? ((TOK_STAR_EQ << 8) | 2u) : ((TOK_STAR << 8) | 1u);
        case uint('%'):
            return (c1 == '=') ? ((TOK_PERCENT_EQ << 8) | 2u) : ((TOK_PERCENT << 8) | 1u);
        case uint('^'):
            return (c1 == '=') ? ((TOK_CARET_EQ << 8) | 2u) : ((TOK_CARET << 8) | 1u);
        case uint('!'):
            return (c1 == '=') ? ((TOK_BANG_EQ << 8) | 2u) : ((TOK_BANG << 8) | 1u);
        case uint('='):
            if (c1 == '=') return (TOK_EQ_EQ << 8) | 2u;
            if (c1 == '>') return (TOK_FAT_ARROW << 8) | 2u;
            return (TOK_EQ << 8) | 1u;
        case uint('&'):
            if (c1 == '&') return (TOK_AMP_AMP << 8) | 2u;
            if (c1 == '=') return (TOK_AMP_EQ << 8) | 2u;
            return (TOK_AMP << 8) | 1u;
        case uint('|'):
            if (c1 == '|') return (TOK_PIPE_PIPE << 8) | 2u;
            if (c1 == '=') return (TOK_PIPE_EQ << 8) | 2u;
            return (TOK_PIPE << 8) | 1u;
        case uint('<'):
            if (c1 == '<') return (c2 == '=') ? ((TOK_SHL_EQ << 8) | 3u) : ((TOK_SHL << 8) | 2u);
            if (c1 == '=') return (TOK_LE << 8) | 2u;
            return (TOK_LT << 8) | 1u;
        case uint('>'):
            if (c1 == '>') return (c2 == '=') ? ((TOK_SHR_EQ << 8) | 3u) : ((TOK_SHR << 8) | 2u);
            if (c1 == '=') return (TOK_GE << 8) | 2u;
            return (TOK_GT << 8) | 1u;
        case uint(':'):
            return (c1 == ':') ? ((TOK_COLON_COLON << 8) | 2u) : ((TOK_COLON << 8) | 1u);
        case uint('.'):
            if (c1 == '.') return (c2 == '=') ? ((TOK_DOT_DOT_EQ << 8) | 3u) : ((TOK_DOT_DOT << 8) | 2u);
            return (TOK_DOT << 8) | 1u;
        default:
            return (TOK_UNKNOWN << 8) | 1u;
    }
}

inline int lex_hex_nibble(uchar c) {
    if (c >= '0' && c <= '9') return int(c - '0');
    if (c >= 'a' && c <= 'f') return int(c - 'a') + 10;
    if (c >= 'A' && c <= 'F') return int(c - 'A') + 10;
    return -1;
}

inline uint decode_escape_char(uchar e) {
    uint u = uint(e);
    switch (u) {
        case uint('n'):  return 10u;
        case uint('r'):  return 13u;
        case uint('t'):  return 9u;
        case uint('0'):  return 0u;
        case uint('\\'): return 92u;
        case uint('\''): return 39u;
        case uint('"'):  return 34u;
        default:         return u;
    }
}

// Returns byte length of char literal ('x', '\n', '\xHH', '\u{H..H}', or UTF-8 2..4B) or 1 for lifetime apostrophe.
inline uint match_char_len(device const uchar* src, uint p, uint src_len) {
    if (p + 2u >= src_len) return 1u;
    uchar c1 = src[p + 1u];
    if (c1 == '\\') {
        if (p + 3u < src_len && src[p + 3u] == '\'') {
            return 4u;
        }
        if (p + 5u < src_len && src[p + 2u] == 'x' &&
            lex_hex_nibble(src[p + 3u]) >= 0 && lex_hex_nibble(src[p + 4u]) >= 0 &&
            src[p + 5u] == '\'') {
            return 6u;
        }
        if (p + 6u < src_len && src[p + 2u] == 'u' && src[p + 3u] == '{') {
            uint q = p + 4u;
            uint digits = 0u;
            while (q < src_len && digits < 6u && lex_hex_nibble(src[q]) >= 0) {
                q++;
                digits++;
            }
            if (digits >= 1u && q + 1u < src_len && src[q] == '}' && src[q + 1u] == '\'') {
                return (q + 2u) - p;
            }
        }
        return 1u;
    }
    if (c1 < 0x80u) {
        if (c1 != '\'' && src[p + 2u] == '\'') {
            return 3u;
        }
        return 1u;
    }
    if ((c1 & 0xE0u) == 0xC0u && p + 3u < src_len && (src[p + 2u] & 0xC0u) == 0x80u && src[p + 3u] == '\'') {
        return 4u;
    }
    if ((c1 & 0xF0u) == 0xE0u && p + 4u < src_len && (src[p + 2u] & 0xC0u) == 0x80u &&
        (src[p + 3u] & 0xC0u) == 0x80u && src[p + 4u] == '\'') {
        return 5u;
    }
    if ((c1 & 0xF8u) == 0xF0u && p + 5u < src_len && (src[p + 2u] & 0xC0u) == 0x80u &&
        (src[p + 3u] & 0xC0u) == 0x80u && (src[p + 4u] & 0xC0u) == 0x80u && src[p + 5u] == '\'') {
        return 6u;
    }
    return 1u;
}

inline uint decode_char_lit(device const uchar* src, uint p, uint clen) {
    uchar c1 = src[p + 1u];
    if (c1 == '\\') {
        if (clen == 4u) {
            return decode_escape_char(src[p + 2u]);
        }
        if (clen == 6u && src[p + 2u] == 'x') {
            return (uint(lex_hex_nibble(src[p + 3u])) << 4) | uint(lex_hex_nibble(src[p + 4u]));
        }
        uint cp = 0u;
        for (uint q = p + 4u; q + 2u < p + clen; q++) {
            cp = (cp << 4) | uint(lex_hex_nibble(src[q]));
        }
        return cp;
    }
    if (clen == 3u) {
        return uint(c1);
    }
    if (clen == 4u) {
        return ((uint(c1) & 0x1Fu) << 6) | (uint(src[p + 2u]) & 0x3Fu);
    }
    if (clen == 5u) {
        return ((uint(c1) & 0x0Fu) << 12) | ((uint(src[p + 2u]) & 0x3Fu) << 6) | (uint(src[p + 3u]) & 0x3Fu);
    }
    return ((uint(c1) & 0x07u) << 18) | ((uint(src[p + 2u]) & 0x3Fu) << 12) |
           ((uint(src[p + 3u]) & 0x3Fu) << 6) | (uint(src[p + 4u]) & 0x3Fu);
}

inline uint scan_ident_end(device const uchar* src, uint start, uint src_len) {
    uint q = start + 1u;
    while (q < src_len && is_ident_cont(src[q])) {
        q++;
    }
    return q;
}

// Single-pass fused identifier scan: computes end, FNV-1a 32-bit hash, and packed keyword bytes.
// Writes `out_kind` and `out_data`, returns `next_p`.
inline uint scan_and_classify_ident(
    device const uchar* src,
    uint p,
    uint src_len,
    uchar c0,
    thread uint& out_kind,
    thread uint& out_data
) {
    uint h = (2166136261u ^ uint(c0)) * 16777619u;
    uint w0 = uint(c0);
    uint w1 = 0u;
    uint q = p + 1u;
    while (q < src_len) {
        uchar cq = src[q];
        if ((CHAR_CLASS[cq] & 0xFEu) != 2u) break;
        uint idx = q - p;
        if (idx < 4u) {
            w0 |= (uint(cq) << (idx * 8u));
        } else if (idx < 8u) {
            w1 |= (uint(cq) << ((idx - 4u) * 8u));
        }
        h = (h ^ uint(cq)) * 16777619u;
        q++;
    }
    uint tlen = q - p;
    uint kind = classify_kw_packed(tlen, w0, w1);
    out_kind = kind;
    out_data = (kind == TOK_IDENT) ? ((h == 0u) ? 1u : h) : 0u;
    return q;
}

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
        ulong half = 0UL;
        if (total_shift == 64u) {
            sig = 0UL;
            rem = res_hi;
            half = 1UL << 63;
        } else {
            sig = res_hi >> total_shift;
            rem = res_hi & ((1UL << total_shift) - 1UL);
            half = 1UL << (total_shift - 1u);
        }
        if (rem > half || (rem == half && (res_lo != 0UL || (sig & 1UL) != 0UL))) {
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

// =============================================================================
// ULTRA-FAST 64-BYTE SWAR VECTORIZED LEXER KERNELS
// =============================================================================

// Pass 1A (Fast): Compute exact 16-state transition summary for each 64-byte chunk.
// Host pads `src_words` up to a multiple of 16 bytes with trailing zeros.
kernel void lex_fast_dfa(
    device const uint* src_words  [[buffer(0)]],
    device ulong*      chunk_dfas [[buffer(1)]],
    constant uint&     src_len    [[buffer(2)]],
    constant uint&     num_chunks [[buffer(3)]],
    uint cid [[thread_position_in_grid]]
) {
    if (cid >= num_chunks) return;

    uint start = cid * FAST_LEX_CHUNK_SIZE;
    uint end = min(start + FAST_LEX_CHUNK_SIZE, src_len);

    ulong map = DFA_IDENTITY;
    bool prev_other = false;

    if (start + FAST_LEX_CHUNK_SIZE <= src_len) {
        // Fast path (>99.99% of chunks): 4 x uint4 (16-byte aligned 128-bit loads) + SWAR skip.
        device const uint4* src_v4 = (device const uint4*)src_words;
        uint vbase = cid * 4u;
        for (uint vi = 0u; vi < 4u; vi++) {
            uint4 v = src_v4[vbase + vi];
            uint m0 = swar_special_mask(v.x);
            uint m1 = swar_special_mask(v.y);
            uint m2 = swar_special_mask(v.z);
            uint m3 = swar_special_mask(v.w);
            if ((m0 | m1 | m2 | m3) == 0u) {
                if (!prev_other) {
                    map = compose_dfa16_fast(map, DFA_STEP_OTHER);
                    prev_other = true;
                }
            } else {
                dfa_apply_word(map, prev_other, v.x, m0);
                dfa_apply_word(map, prev_other, v.y, m1);
                dfa_apply_word(map, prev_other, v.z, m2);
                dfa_apply_word(map, prev_other, v.w, m3);
            }
        }
    } else {
        // Partial final chunk: 4-byte SWAR words while fully in-bounds, then remaining 1..3 bytes.
        uint p = start;
        while (p + 4u <= end) {
            uint w = src_words[p >> 2];
            uint m = swar_special_mask(w);
            dfa_apply_word(map, prev_other, w, m);
            p += 4u;
        }
        if (p < end) {
            uint w = src_words[p >> 2];
            uint rem = end - p;
            for (uint b = 0u; b < rem; b++) {
                dfa_apply_byte(map, prev_other, uchar((w >> (b * 8u)) & 0xFFu));
            }
        }
    }

    chunk_dfas[cid] = map;
}

// SWAR fast-skip helper when `st != ST_NORM` inside a 64B chunk.
// Strictly advances `p` by at least 1 byte (or reaches `end`), returning uint2(new_p, new_st).
inline uint2 skip_non_norm_fast(
    device const uchar* src,
    device const uint*  src_words,
    uint p,
    uint end,
    uint st
) {
    if (st == ST_LINE_CMT) {
        while (p < end && (p & 3u) != 0u && src[p] != '\n') p++;
        if ((p & 3u) == 0u) {
            while (p + 4u <= end && swar_has_zero_byte(src_words[p >> 2] ^ 0x0A0A0A0Au) == 0u) p += 4u;
            while (p < end && src[p] != '\n') p++;
        }
        if (p < end) {
            st = ST_NORM;
            p++;
        }
    } else if (st == ST_STR) {
        while (p < end && (p & 3u) != 0u) {
            uchar sc = src[p];
            if (sc == '"' || sc == '\\') break;
            p++;
        }
        if ((p & 3u) == 0u) {
            while (p + 4u <= end) {
                uint w = src_words[p >> 2];
                if ((swar_has_zero_byte(w ^ 0x22222222u) | swar_has_zero_byte(w ^ 0x5C5C5C5Cu)) != 0u) break;
                p += 4u;
            }
            while (p < end) {
                uchar sc = src[p];
                if (sc == '"' || sc == '\\') break;
                p++;
            }
        }
        if (p < end) {
            st = dfa_step_fast(st, src[p]);
            p++;
        }
    } else if (st == ST_B1 || st == ST_B2 || st == ST_B3) {
        while (p < end && (p & 3u) != 0u) {
            uchar bc = src[p];
            if (bc == '/' || bc == '*') break;
            p++;
        }
        if ((p & 3u) == 0u) {
            while (p + 4u <= end) {
                uint w = src_words[p >> 2];
                if ((swar_has_zero_byte(w ^ 0x2F2F2F2Fu) | swar_has_zero_byte(w ^ 0x2A2A2A2Au)) != 0u) break;
                p += 4u;
            }
            while (p < end) {
                uchar bc = src[p];
                if (bc == '/' || bc == '*') break;
                p++;
            }
        }
        if (p < end) {
            st = dfa_step_fast(st, src[p]);
            p++;
        }
    } else {
        st = dfa_step_fast(st, src[p]);
        p++;
    }
    return uint2(p, st);
}

// SWAR fast-skip helper for whitespace runs (skips 4 spaces `0x20202020` per cycle on indentation).
inline uint skip_ws_fast(
    device const uchar* src,
    device const uint*  src_words,
    uint p,
    uint end
) {
    p++;
    if (p < end && CHAR_CLASS[src[p]] == CC_WS) {
        while (p < end && (p & 3u) != 0u && CHAR_CLASS[src[p]] == CC_WS) p++;
        if ((p & 3u) == 0u) {
            while (p + 4u <= end && src_words[p >> 2] == 0x20202020u) p += 4u;
            while (p < end && CHAR_CLASS[src[p]] == CC_WS) p++;
        }
    }
    return p;
}

// Pass 1C (Fast): Count tokens starting in each 64-byte chunk.
kernel void lex_fast_count(
    device const uchar* src          [[buffer(0)]],
    device const ulong* scanned_dfas [[buffer(1)]],
    device uint*        chunk_counts [[buffer(2)]],
    constant uint&      src_len      [[buffer(3)]],
    constant uint&      num_chunks   [[buffer(4)]],
    uint cid [[thread_position_in_grid]]
) {
    if (cid >= num_chunks) return;

    device const uint* src_words = (device const uint*)src;
    uint start = cid * FAST_LEX_CHUNK_SIZE;
    uint end = min(start + FAST_LEX_CHUNK_SIZE, src_len);
    uint entry_st = uint(scanned_dfas[cid] & 0xFUL);
    uint2 synced = lex_sync_start(src, src_len, cid, start, end, entry_st);
    uint p = synced.x;
    uint st = synced.y;
    uint count = 0u;

    for (uint guard = 0u; guard <= FAST_LEX_CHUNK_SIZE && p < end; guard++) {
        if (st != ST_NORM) {
            uint2 next = skip_non_norm_fast(src, src_words, p, end, st);
            p = next.x;
            st = next.y;
            continue;
        }

        uchar c = src[p];
        uchar cls = CHAR_CLASS[c];
        if (cls == CC_WS) {
            p = skip_ws_fast(src, src_words, p, end);
        } else if (cls == CC_ALPHA) {
            if (c == 'b' && p + 1u < src_len && src[p + 1u] == '\'') {
                uint clen = match_char_len(src, p + 1u, src_len);
                p += (clen >= 3u) ? (1u + clen) : 1u;
            } else if (c == 'b' && p + 1u < src_len && src[p + 1u] == '"') {
                p = scan_string_end_fast(src, src_words, p + 1u, src_len);
            } else {
                p = scan_ident_end(src, p, src_len);
            }
            count++;
        } else if (cls == CC_DIGIT) {
            p = scan_num_end(src, p, src_len);
            count++;
        } else if (cls == CC_PUNCT) {
            p++;
            count++;
        } else if (cls == CC_OP) {
            uint packed = match_op_packed(src, p, src_len);
            p += (packed & 0xFFu);
            count++;
        } else if (cls == CC_SLASH) {
            uchar c1 = (p + 1u < src_len) ? src[p + 1u] : 0;
            if (c1 == '/') {
                p += 2u;
                st = ST_LINE_CMT;
            } else if (c1 == '*') {
                p += 2u;
                st = ST_B1;
            } else {
                count++;
                p += (c1 == '=') ? 2u : 1u;
            }
        } else if (cls == CC_QUOTE) {
            p = scan_string_end_fast(src, src_words, p, src_len);
            count++;
        } else if (cls == CC_TICK) {
            p += match_char_len(src, p, src_len);
            count++;
        } else {
            p++;
            count++;
        }
    }

    chunk_counts[cid] = count;
}

// Pass 1E (Fast): Emit compacted tokens directly into global flat buffer (zero atomics).
kernel void lex_fast_emit(
    device const uchar* src           [[buffer(0)]],
    device const ulong* scanned_dfas  [[buffer(1)]],
    device const uint*  chunk_offsets [[buffer(2)]],
    device Token*       out_tokens    [[buffer(3)]],
    device uint*        out_hi32      [[buffer(4)]],
    constant uint&      src_len       [[buffer(5)]],
    constant uint&      num_chunks    [[buffer(6)]],
    uint cid [[thread_position_in_grid]]
) {
    if (cid >= num_chunks) return;

    device const uint* src_words = (device const uint*)src;
    uint start = cid * FAST_LEX_CHUNK_SIZE;
    uint end = min(start + FAST_LEX_CHUNK_SIZE, src_len);
    uint entry_st = uint(scanned_dfas[cid] & 0xFUL);
    uint2 synced = lex_sync_start(src, src_len, cid, start, end, entry_st);
    uint p = synced.x;
    uint st = synced.y;
    uint base = chunk_offsets[cid];
    uint count = 0u;

    for (uint guard = 0u; guard <= FAST_LEX_CHUNK_SIZE && p < end; guard++) {
        if (st != ST_NORM) {
            uint2 next = skip_non_norm_fast(src, src_words, p, end, st);
            p = next.x;
            st = next.y;
            continue;
        }

        uchar c = src[p];
        uchar cls = CHAR_CLASS[c];
        if (cls == CC_WS) {
            p = skip_ws_fast(src, src_words, p, end);
        } else if (cls == CC_ALPHA) {
            if (c == 'b' && p + 1u < src_len && src[p + 1u] == '\'') {
                uint clen = match_char_len(src, p + 1u, src_len);
                if (clen >= 3u) {
                    uint tdata = decode_char_lit(src, p + 1u, clen);
                    uint idx = base + count;
                    out_tokens[idx] = Token{TOK_CHAR, p, 1u + clen, tdata};
                    out_hi32[idx] = 1u;
                    count++;
                    p += 1u + clen;
                    continue;
                }
            } else if (c == 'b' && p + 1u < src_len && src[p + 1u] == '"') {
                uint next_p = scan_string_end_fast(src, src_words, p + 1u, src_len);
                uint idx = base + count;
                out_tokens[idx] = Token{TOK_STRING, p, next_p - p, 0u};
                out_hi32[idx] = 1u;
                count++;
                p = next_p;
                continue;
            }
            uint kind = TOK_IDENT;
            uint data = 0u;
            uint next_p = scan_and_classify_ident(src, p, src_len, c, kind, data);
            uint idx = base + count;
            out_tokens[idx] = Token{kind, p, next_p - p, data};
            out_hi32[idx] = 0u;
            count++;
            p = next_p;
        } else if (cls == CC_PUNCT) {
            uint idx = base + count;
            out_tokens[idx] = Token{uint(PUNCT_TOK[c]), p, 1u, 0u};
            out_hi32[idx] = 0u;
            count++;
            p++;
        } else if (cls == CC_OP) {
            uint packed = match_op_packed(src, p, src_len);
            uint tlen = packed & 0xFFu;
            uint kind = packed >> 8;
            uint idx = base + count;
            out_tokens[idx] = Token{kind, p, tlen, 0u};
            out_hi32[idx] = 0u;
            count++;
            p += tlen;
        } else if (cls == CC_DIGIT) {
            uint nkind = TOK_INT;
            ulong val = 0UL;
            uint next_p = scan_and_parse_num(src, p, src_len, c, nkind, val);
            uint idx = base + count;
            out_tokens[idx] = Token{nkind, p, next_p - p, uint(val & 0xFFFFFFFFUL)};
            out_hi32[idx] = uint(val >> 32);
            count++;
            p = next_p;
        } else if (cls == CC_SLASH) {
            uchar c1 = (p + 1u < src_len) ? src[p + 1u] : 0;
            if (c1 == '/') {
                p += 2u;
                st = ST_LINE_CMT;
            } else if (c1 == '*') {
                p += 2u;
                st = ST_B1;
            } else {
                uint tlen = (c1 == '=') ? 2u : 1u;
                uint tkind = (c1 == '=') ? TOK_SLASH_EQ : TOK_SLASH;
                uint idx = base + count;
                out_tokens[idx] = Token{tkind, p, tlen, 0u};
                out_hi32[idx] = 0u;
                count++;
                p += tlen;
            }
        } else if (cls == CC_QUOTE) {
            uint next_p = scan_string_end_fast(src, src_words, p, src_len);
            uint idx = base + count;
            out_tokens[idx] = Token{TOK_STRING, p, next_p - p, 0u};
            out_hi32[idx] = 0u;
            count++;
            p = next_p;
        } else if (cls == CC_TICK) {
            uint clen = match_char_len(src, p, src_len);
            uint tkind = TOK_APOSTROPHE;
            uint tdata = 0u;
            if (clen >= 3u) {
                tkind = TOK_CHAR;
                tdata = decode_char_lit(src, p, clen);
            }
            uint idx = base + count;
            out_tokens[idx] = Token{tkind, p, clen, tdata};
            out_hi32[idx] = 0u;
            count++;
            p += clen;
        } else {
            uint idx = base + count;
            out_tokens[idx] = Token{TOK_UNKNOWN, p, 1u, 0u};
            out_hi32[idx] = 0u;
            count++;
            p++;
        }
    }
}

// =============================================================================
// BACKWARD-COMPATIBLE 256-BYTE LEXER KERNELS (FULL RUST TOKEN COVERAGE)
// =============================================================================

// Pass 1A: Compute exact 16-state transition summary for each 256-byte chunk.
kernel void lex_chunk_dfa(
    device const uchar* src        [[buffer(0)]],
    device ulong*       chunk_dfas [[buffer(1)]],
    constant uint&      src_len    [[buffer(2)]],
    constant uint&      num_chunks [[buffer(3)]],
    uint cid [[thread_position_in_grid]]
) {
    if (cid >= num_chunks) return;

    uint start = cid * LEX_CHUNK_SIZE;
    uint end = min(start + LEX_CHUNK_SIZE, src_len);

    ulong map = DFA_IDENTITY;
    bool prev_other = false;

    for (uint p = start; p < end; p++) {
        dfa_apply_byte(map, prev_other, src[p]);
    }

    chunk_dfas[cid] = map;
}

// Pass 1C: Count tokens starting in each 256-byte chunk.
kernel void lex_chunk_count(
    device const uchar* src          [[buffer(0)]],
    device const ulong* scanned_dfas [[buffer(1)]],
    device uint*        chunk_counts [[buffer(2)]],
    constant uint&      src_len      [[buffer(3)]],
    constant uint&      num_chunks   [[buffer(4)]],
    uint cid [[thread_position_in_grid]]
) {
    if (cid >= num_chunks) return;

    uint start = cid * LEX_CHUNK_SIZE;
    uint end = min(start + LEX_CHUNK_SIZE, src_len);
    uint entry_st = uint(scanned_dfas[cid] & 0xFUL);
    uint2 synced = lex_sync_start(src, src_len, cid, start, end, entry_st);
    uint p = synced.x;
    uint st = synced.y;
    uint count = 0u;

    for (uint guard = 0u; guard <= LEX_CHUNK_SIZE && p < end; guard++) {
        uchar c = src[p];
        if (st != ST_NORM) {
            st = dfa_step_fast(st, c);
            p++;
        } else {
            uchar cls = CHAR_CLASS[c];
            if (cls == CC_WS) {
                p++;
            } else if (cls == CC_ALPHA) {
                if (c == 'b' && p + 1u < src_len && src[p + 1u] == '\'') {
                    uint clen = match_char_len(src, p + 1u, src_len);
                    p += (clen >= 3u) ? (1u + clen) : 1u;
                } else if (c == 'b' && p + 1u < src_len && src[p + 1u] == '"') {
                    p = scan_string_end(src, p + 1u, src_len);
                } else {
                    p = scan_ident_end(src, p, src_len);
                }
                count++;
            } else if (cls == CC_DIGIT) {
                p = scan_num_end(src, p, src_len);
                count++;
            } else if (cls == CC_PUNCT) {
                p++;
                count++;
            } else if (cls == CC_OP) {
                uint packed = match_op_packed(src, p, src_len);
                p += (packed & 0xFFu);
                count++;
            } else if (cls == CC_SLASH) {
                uchar c1 = (p + 1u < src_len) ? src[p + 1u] : 0;
                if (c1 == '/') {
                    p += 2u;
                    st = ST_LINE_CMT;
                } else if (c1 == '*') {
                    p += 2u;
                    st = ST_B1;
                } else {
                    count++;
                    p += (c1 == '=') ? 2u : 1u;
                }
            } else if (cls == CC_QUOTE) {
                p = scan_string_end(src, p, src_len);
                count++;
            } else if (cls == CC_TICK) {
                p += match_char_len(src, p, src_len);
                count++;
            } else {
                p++;
                count++;
            }
        }
    }

    chunk_counts[cid] = count;
}

// Pass 1E: Emit compacted tokens directly into global flat buffer.
kernel void lex_chunk_emit(
    device const uchar* src           [[buffer(0)]],
    device const ulong* scanned_dfas  [[buffer(1)]],
    device const uint*  chunk_offsets [[buffer(2)]],
    device Token*       out_tokens    [[buffer(3)]],
    device uint*        out_hi32      [[buffer(4)]],
    constant uint&      src_len       [[buffer(5)]],
    constant uint&      num_chunks    [[buffer(6)]],
    uint cid [[thread_position_in_grid]]
) {
    if (cid >= num_chunks) return;

    uint start = cid * LEX_CHUNK_SIZE;
    uint end = min(start + LEX_CHUNK_SIZE, src_len);
    uint entry_st = uint(scanned_dfas[cid] & 0xFUL);
    uint2 synced = lex_sync_start(src, src_len, cid, start, end, entry_st);
    uint p = synced.x;
    uint st = synced.y;
    uint base = chunk_offsets[cid];
    uint count = 0u;

    for (uint guard = 0u; guard <= LEX_CHUNK_SIZE && p < end; guard++) {
        uchar c = src[p];
        if (st != ST_NORM) {
            st = dfa_step_fast(st, c);
            p++;
        } else {
            uchar cls = CHAR_CLASS[c];
            if (cls == CC_WS) {
                p++;
            } else if (cls == CC_ALPHA) {
                if (c == 'b' && p + 1u < src_len && src[p + 1u] == '\'') {
                    uint clen = match_char_len(src, p + 1u, src_len);
                    if (clen >= 3u) {
                        uint tdata = decode_char_lit(src, p + 1u, clen);
                        uint idx = base + count;
                        out_tokens[idx] = Token{TOK_CHAR, p, 1u + clen, tdata};
                        out_hi32[idx] = 1u;
                        count++;
                        p += 1u + clen;
                        continue;
                    }
                } else if (c == 'b' && p + 1u < src_len && src[p + 1u] == '"') {
                    uint next_p = scan_string_end(src, p + 1u, src_len);
                    uint idx = base + count;
                    out_tokens[idx] = Token{TOK_STRING, p, next_p - p, 0u};
                    out_hi32[idx] = 1u;
                    count++;
                    p = next_p;
                    continue;
                }
                uint kind = TOK_IDENT;
                uint data = 0u;
                uint next_p = scan_and_classify_ident(src, p, src_len, c, kind, data);
                uint idx = base + count;
                out_tokens[idx] = Token{kind, p, next_p - p, data};
                out_hi32[idx] = 0u;
                count++;
                p = next_p;
            } else if (cls == CC_PUNCT) {
                uint idx = base + count;
                out_tokens[idx] = Token{uint(PUNCT_TOK[c]), p, 1u, 0u};
                out_hi32[idx] = 0u;
                count++;
                p++;
            } else if (cls == CC_OP) {
                uint packed = match_op_packed(src, p, src_len);
                uint tlen = packed & 0xFFu;
                uint kind = packed >> 8;
                uint idx = base + count;
                out_tokens[idx] = Token{kind, p, tlen, 0u};
                out_hi32[idx] = 0u;
                count++;
                p += tlen;
            } else if (cls == CC_DIGIT) {
                uint nkind = TOK_INT;
                ulong val = 0UL;
                uint next_p = scan_and_parse_num(src, p, src_len, c, nkind, val);
                uint idx = base + count;
                out_tokens[idx] = Token{nkind, p, next_p - p, uint(val & 0xFFFFFFFFUL)};
                out_hi32[idx] = uint(val >> 32);
                count++;
                p = next_p;
            } else if (cls == CC_SLASH) {
                uchar c1 = (p + 1u < src_len) ? src[p + 1u] : 0;
                if (c1 == '/') {
                    p += 2u;
                    st = ST_LINE_CMT;
                } else if (c1 == '*') {
                    p += 2u;
                    st = ST_B1;
                } else {
                    uint tlen = (c1 == '=') ? 2u : 1u;
                    uint tkind = (c1 == '=') ? TOK_SLASH_EQ : TOK_SLASH;
                    uint idx = base + count;
                    out_tokens[idx] = Token{tkind, p, tlen, 0u};
                    out_hi32[idx] = 0u;
                    count++;
                    p += tlen;
                }
            } else if (cls == CC_QUOTE) {
                uint next_p = scan_string_end(src, p, src_len);
                uint idx = base + count;
                out_tokens[idx] = Token{TOK_STRING, p, next_p - p, 0u};
                out_hi32[idx] = 0u;
                count++;
                p = next_p;
            } else if (cls == CC_TICK) {
                uint clen = match_char_len(src, p, src_len);
                uint tkind = TOK_APOSTROPHE;
                uint tdata = 0u;
                if (clen >= 3u) {
                    tkind = TOK_CHAR;
                    tdata = decode_char_lit(src, p, clen);
                }
                uint idx = base + count;
                out_tokens[idx] = Token{tkind, p, clen, tdata};
                out_hi32[idx] = 0u;
                count++;
                p += clen;
            } else {
                uint idx = base + count;
                out_tokens[idx] = Token{TOK_UNKNOWN, p, 1u, 0u};
                out_hi32[idx] = 0u;
                count++;
                p++;
            }
        }
    }
}
