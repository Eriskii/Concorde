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

