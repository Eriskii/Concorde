// Parallel chunked 16-state associative DFA Rust lexer.
//
// Pass 1A (lex_chunk_dfa):   Each thread computes the exact 16-state transition map for a 256B chunk.
// Pass 1B (scan_dfa_*):      Associative prefix scan gives exact entry DFA state for every chunk.
// Pass 1C (lex_chunk_count): Each thread counts tokens starting inside its chunk (exact boundary continuity).
// Pass 1D (scan_u32_*):      Exclusive prefix sum gives exact output offset for each chunk.
// Pass 1E (lex_chunk_emit):  Each thread emits dense flat tokens directly into global output (zero atomics).

constant ulong DFA_STEP_OTHER   = 0x00BBB88855533200UL;
constant ulong DFA_STEP_SLASH   = 0x008CC59906633221UL;
constant ulong DFA_STEP_STAR    = 0x00DBDABA78733250UL;
constant ulong DFA_STEP_QUOTE   = 0x00BBB88855530233UL;
constant ulong DFA_STEP_BSLASH  = 0x00BBB88855534200UL;
constant ulong DFA_STEP_NEWLINE = 0x00BBB88855533000UL;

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
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline bool is_alpha(uchar c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

inline bool is_digit(uchar c) {
    return c >= '0' && c <= '9';
}

inline bool is_ident_cont(uchar c) {
    return is_alpha(c) || is_digit(c);
}

inline bool is_op_char(uchar c) {
    return c == '+' || c == '-' || c == '*' || c == '%' ||
           c == '&' || c == '|' || c == '^' || c == '!' ||
           c == '=' || c == '<' || c == '>';
}

inline uint fnv1a_range(device const uchar* src, uint start, uint len) {
    uint h = 2166136261u;
    for (uint i = 0u; i < len; i++) {
        h ^= uint(src[start + i]);
        h *= 16777619u;
    }
    return (h == 0u) ? 1u : h;
}

inline uint classify_ident_or_kw(device const uchar* src, uint start, uint len) {
    if (len == 2u) {
        uchar c0 = src[start], c1 = src[start + 1u];
        if (c0 == 'f' && c1 == 'n') return TOK_KW_FN;
        if (c0 == 'i' && c1 == 'f') return TOK_KW_IF;
    } else if (len == 3u) {
        uchar c0 = src[start], c1 = src[start + 1u], c2 = src[start + 2u];
        if (c0 == 'l' && c1 == 'e' && c2 == 't') return TOK_KW_LET;
        if (c0 == 'm' && c1 == 'u' && c2 == 't') return TOK_KW_MUT;
        if (c0 == 'p' && c1 == 'u' && c2 == 'b') return TOK_KW_PUB;
    } else if (len == 4u) {
        uchar c0 = src[start], c1 = src[start + 1u], c2 = src[start + 2u], c3 = src[start + 3u];
        if (c0 == 'e' && c1 == 'l' && c2 == 's' && c3 == 'e') return TOK_KW_ELSE;
        if (c0 == 'l' && c1 == 'o' && c2 == 'o' && c3 == 'p') return TOK_KW_LOOP;
        if (c0 == 't' && c1 == 'r' && c2 == 'u' && c3 == 'e') return TOK_KW_TRUE;
    } else if (len == 5u) {
        uchar c0 = src[start], c1 = src[start + 1u], c2 = src[start + 2u], c3 = src[start + 3u], c4 = src[start + 4u];
        if (c0 == 'w' && c1 == 'h' && c2 == 'i' && c3 == 'l' && c4 == 'e') return TOK_KW_WHILE;
        if (c0 == 'b' && c1 == 'r' && c2 == 'e' && c3 == 'a' && c4 == 'k') return TOK_KW_BREAK;
        if (c0 == 'f' && c1 == 'a' && c2 == 'l' && c3 == 's' && c4 == 'e') return TOK_KW_FALSE;
    } else if (len == 6u) {
        if (src[start] == 'r' && src[start+1u] == 'e' && src[start+2u] == 't' &&
            src[start+3u] == 'u' && src[start+4u] == 'r' && src[start+5u] == 'n') {
            return TOK_KW_RETURN;
        }
    } else if (len == 8u) {
        if (src[start] == 'c' && src[start+1u] == 'o' && src[start+2u] == 'n' &&
            src[start+3u] == 't' && src[start+4u] == 'i' && src[start+5u] == 'n' &&
            src[start+6u] == 'u' && src[start+7u] == 'e') {
            return TOK_KW_CONTINUE;
        }
    }
    return TOK_IDENT;
}

// Returns packed `(tok_kind << 8) | tok_len` for an operator starting at `p`.
inline uint match_op_packed(device const uchar* src, uint p, uint src_len) {
    uchar c0 = src[p];
    uchar c1 = (p + 1u < src_len) ? src[p + 1u] : 0;
    uchar c2 = (p + 2u < src_len) ? src[p + 2u] : 0;

    if (c0 == '+') return (c1 == '=') ? ((TOK_PLUS_EQ << 8) | 2u) : ((TOK_PLUS << 8) | 1u);
    if (c0 == '-') {
        if (c1 == '>') return (TOK_ARROW << 8) | 2u;
        if (c1 == '=') return (TOK_MINUS_EQ << 8) | 2u;
        return (TOK_MINUS << 8) | 1u;
    }
    if (c0 == '*') return (c1 == '=') ? ((TOK_STAR_EQ << 8) | 2u) : ((TOK_STAR << 8) | 1u);
    if (c0 == '%') return (c1 == '=') ? ((TOK_PERCENT_EQ << 8) | 2u) : ((TOK_PERCENT << 8) | 1u);
    if (c0 == '^') return (c1 == '=') ? ((TOK_CARET_EQ << 8) | 2u) : ((TOK_CARET << 8) | 1u);
    if (c0 == '!') return (c1 == '=') ? ((TOK_BANG_EQ << 8) | 2u) : ((TOK_BANG << 8) | 1u);
    if (c0 == '=') return (c1 == '=') ? ((TOK_EQ_EQ << 8) | 2u) : ((TOK_EQ << 8) | 1u);
    if (c0 == '&') {
        if (c1 == '&') return (TOK_AMP_AMP << 8) | 2u;
        if (c1 == '=') return (TOK_AMP_EQ << 8) | 2u;
        return (TOK_AMP << 8) | 1u;
    }
    if (c0 == '|') {
        if (c1 == '|') return (TOK_PIPE_PIPE << 8) | 2u;
        if (c1 == '=') return (TOK_PIPE_EQ << 8) | 2u;
        return (TOK_PIPE << 8) | 1u;
    }
    if (c0 == '<') {
        if (c1 == '<' && c2 == '=') return (TOK_SHL_EQ << 8) | 3u;
        if (c1 == '<') return (TOK_SHL << 8) | 2u;
        if (c1 == '=') return (TOK_LE << 8) | 2u;
        return (TOK_LT << 8) | 1u;
    }
    if (c0 == '>') {
        if (c1 == '>' && c2 == '=') return (TOK_SHR_EQ << 8) | 3u;
        if (c1 == '>') return (TOK_SHR << 8) | 2u;
        if (c1 == '=') return (TOK_GE << 8) | 2u;
        return (TOK_GT << 8) | 1u;
    }
    return (TOK_UNKNOWN << 8) | 1u;
}

inline uint classify_punct(uchar c) {
    if (c == '(') return TOK_LPAREN;
    if (c == ')') return TOK_RPAREN;
    if (c == '{') return TOK_LBRACE;
    if (c == '}') return TOK_RBRACE;
    if (c == '[') return TOK_LBRACKET;
    if (c == ']') return TOK_RBRACKET;
    if (c == ',') return TOK_COMMA;
    if (c == ';') return TOK_SEMI;
    if (c == ':') return TOK_COLON;
    return TOK_UNKNOWN;
}

inline ulong parse_int_literal(device const uchar* src, uint start, uint len) {
    ulong val = 0UL;
    uint i = 0u;
    uint base = 10u;

    if (len >= 2u && src[start] == '0') {
        uchar p = src[start + 1u];
        if (p == 'x' || p == 'X') { base = 16u; i = 2u; }
        else if (p == 'b' || p == 'B') { base = 2u; i = 2u; }
        else if (p == 'o' || p == 'O') { base = 8u; i = 2u; }
    }

    for (; i < len; i++) {
        uchar c = src[start + i];
        if (c == '_') continue;
        uint d = 99u;
        if (c >= '0' && c <= '9') d = uint(c - '0');
        else if (base == 16u && c >= 'a' && c <= 'f') d = uint(c - 'a') + 10u;
        else if (base == 16u && c >= 'A' && c <= 'F') d = uint(c - 'A') + 10u;
        else break;
        if (d >= base) break;
        val = val * ulong(base) + ulong(d);
    }
    return val;
}

inline uint scan_ident_end(device const uchar* src, uint start, uint src_len) {
    uint q = start + 1u;
    while (q < src_len && is_ident_cont(src[q])) {
        q++;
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

// Synchronizes chunk start cursor and DFA state across 256-byte chunk boundaries.
// Uses strictly forward-striding loops so Apple AGX LLVM compiles cleanly.
// Returns uint2(synced_p, synced_st).
inline uint2 lex_sync_start(device const uchar* src, uint src_len, uint cid, uint start, uint end, uint st) {
    uint p = start;
    if (cid > 0u && p < end) {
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
            uint prev_idx = start - 1u;
            uchar prev = src[prev_idx];
            uchar cur = src[p];
            if (is_ident_cont(prev) && is_ident_cont(cur)) {
                uint q = p;
                while (q < end && is_ident_cont(src[q])) {
                    q++;
                }
                p = q;
            } else if (is_op_char(prev) && is_op_char(cur)) {
                // `cid > 0` implies `start >= 256 >= 16`. Scan forward over the 16 bytes before
                // `start` to locate the beginning of the contiguous operator run, then replay.
                uint win = start - 16u;
                uint run_start = start;
                for (uint i = 0u; i < 16u; i++) {
                    if (is_op_char(src[win + i])) {
                        if (run_start == start) run_start = win + i;
                    } else {
                        run_start = start;
                    }
                }
                uint k = run_start;
                for (uint step = 0u; step < 16u; step++) {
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
        uchar c = src[p];
        if (c == '/') {
            map = compose_dfa16(map, DFA_STEP_SLASH);
            prev_other = false;
        } else if (c == '*') {
            map = compose_dfa16(map, DFA_STEP_STAR);
            prev_other = false;
        } else if (c == '"') {
            map = compose_dfa16(map, DFA_STEP_QUOTE);
            prev_other = false;
        } else if (c == '\\') {
            map = compose_dfa16(map, DFA_STEP_BSLASH);
            prev_other = false;
        } else if (c == '\n') {
            map = compose_dfa16(map, DFA_STEP_NEWLINE);
            prev_other = false;
        } else if (!prev_other) {
            map = compose_dfa16(map, DFA_STEP_OTHER);
            prev_other = true;
        }
    }

    chunk_dfas[cid] = map;
}

// Pass 1C: Count tokens starting in each 256-byte chunk.
kernel void lex_chunk_count(
    device const uchar* src            [[buffer(0)]],
    device const ulong* scanned_dfas   [[buffer(1)]],
    device uint*        chunk_counts   [[buffer(2)]],
    constant uint&      src_len        [[buffer(3)]],
    constant uint&      num_chunks     [[buffer(4)]],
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
        } else if (is_ws(c)) {
            p++;
        } else if (c == '/') {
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
        } else if (c == '"') {
            p = scan_string_end(src, p, src_len);
            count++;
        } else if (is_alpha(c) || is_digit(c)) {
            p = scan_ident_end(src, p, src_len);
            count++;
        } else if (is_op_char(c)) {
            uint packed = match_op_packed(src, p, src_len);
            p += (packed & 0xFFu);
            count++;
        } else {
            p++;
            count++;
        }
    }

    chunk_counts[cid] = count;
}

// Pass 1E: Emit compacted tokens directly into global flat buffer.
kernel void lex_chunk_emit(
    device const uchar* src            [[buffer(0)]],
    device const ulong* scanned_dfas   [[buffer(1)]],
    device const uint*  chunk_offsets  [[buffer(2)]],
    device Token*       out_tokens     [[buffer(3)]],
    device uint*        out_hi32       [[buffer(4)]],
    constant uint&      src_len        [[buffer(5)]],
    constant uint&      num_chunks     [[buffer(6)]],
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
        } else if (is_ws(c)) {
            p++;
        } else if (c == '/') {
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
                out_tokens[base + count] = Token{tkind, p, tlen, 0u};
                out_hi32[base + count] = 0u;
                count++;
                p += tlen;
            }
        } else if (c == '"') {
            uint next_p = scan_string_end(src, p, src_len);
            out_tokens[base + count] = Token{TOK_STRING, p, next_p - p, 0u};
            out_hi32[base + count] = 0u;
            count++;
            p = next_p;
        } else if (is_alpha(c)) {
            uint next_p = scan_ident_end(src, p, src_len);
            uint tlen = next_p - p;
            uint kind = classify_ident_or_kw(src, p, tlen);
            uint data = (kind == TOK_IDENT) ? fnv1a_range(src, p, tlen) : 0u;
            out_tokens[base + count] = Token{kind, p, tlen, data};
            out_hi32[base + count] = 0u;
            count++;
            p = next_p;
        } else if (is_digit(c)) {
            uint next_p = scan_ident_end(src, p, src_len);
            uint tlen = next_p - p;
            ulong val = parse_int_literal(src, p, tlen);
            out_tokens[base + count] = Token{TOK_INT, p, tlen, uint(val & 0xFFFFFFFFUL)};
            out_hi32[base + count] = uint(val >> 32);
            count++;
            p = next_p;
        } else if (is_op_char(c)) {
            uint packed = match_op_packed(src, p, src_len);
            uint tlen = packed & 0xFFu;
            uint kind = packed >> 8;
            out_tokens[base + count] = Token{kind, p, tlen, 0u};
            out_hi32[base + count] = 0u;
            count++;
            p += tlen;
        } else {
            uint kind = classify_punct(c);
            out_tokens[base + count] = Token{kind, p, 1u, 0u};
            out_hi32[base + count] = 0u;
            count++;
            p++;
        }
    }
}
