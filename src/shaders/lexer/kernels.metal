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
