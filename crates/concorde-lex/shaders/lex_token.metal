// One token of rustc_lexer's `advance_token`, starting in a clean state at byte `p`.

constant uint K_SKIP = 250u;   // whitespace or plain comment: no token
constant uint K_CROSS = 251u;  // the token runs into the next chunk

struct Tok {
    uint kind;   // TK_*, K_SKIP or K_CROSS
    uint end;    // one past the last byte (CROSS: unused)
    uint flags;  // TF_* (for CROSS: of the token being scanned)
    uint aux;    // before interning: name start (Ident, Lifetime), suffix start or NO_SYM (literals), punct char,
                 // error code
    uint cls;    // CROSS only: CLS_*
    uint cnt;    // CROSS only: depth or hash count
    uint ckind;  // CROSS only: kind the token will have (TK_*, or K_SKIP for a plain block comment)
};

inline Tok mk(uint kind, uint end, uint flags, uint aux) {
    Tok t;
    t.kind = kind;
    t.end = end;
    t.flags = flags;
    t.aux = aux;
    t.cls = 0u;
    t.cnt = 0u;
    t.ckind = 0u;
    return t;
}

inline Tok mk_err(uint code, uint end) { return mk(TK_ERROR, end, 0u, code); }

inline Tok mk_cross(uint cls, uint cnt, uint ckind, uint flags) {
    Tok t = mk(K_CROSS, 0u, flags, 0u);
    t.cls = cls;
    t.cnt = cnt;
    t.ckind = ckind;
    return t;
}

// A literal ending at `qend` (just past its closing delimiter), plus an optional suffix identifier.
__attribute__((noinline)) Tok lit_tok(thread const Src& s, uint kind, uint qend) {
    uint se = eat_identifier(s, qend);
    return mk(kind, se, 0u, se > qend ? qend : NO_SYM);
}

// Completes a string, char, raw string or block comment whose scan ended with `r` (not a crossing).
__attribute__((noinline)) Tok finish(thread const Src& s, uint cls, uint ckind, uint flags, Scan r) {
    bool done = r.st == ST_DONE;
    switch (cls) {
        case CLS_STR:
            return done ? lit_tok(s, ckind, r.pos) : mk_err(LEX_ERR_UNTERM_STR, r.pos);
        case CLS_CHAR:
            return done ? lit_tok(s, ckind, r.pos) : mk_err(LEX_ERR_UNTERM_CHAR, r.pos);
        case CLS_BLOCK:
            if (!done) return mk_err(LEX_ERR_UNTERM_BLOCK_COMMENT, r.pos);
            return ckind == K_SKIP ? mk(K_SKIP, r.pos, 0u, 0u) : mk(TK_DOC_COMMENT, r.pos, flags, 0u);
        default:
            if (!done) return mk_err(LEX_ERR_UNTERM_RAW_STR, r.pos);
            if (r.cnt > 255u) return mk_err(LEX_ERR_RAW_TOO_MANY_HASHES, r.pos);
            return lit_tok(s, ckind, r.pos);
    }
}

inline Tok from_scan(thread const Src& s, uint cls, uint ckind, uint flags, Scan r) {
    if (r.st == ST_CROSS) return mk_cross(cls, r.cnt, ckind, flags);
    return finish(s, cls, ckind, flags, r);
}

inline Tok lex_ws(thread const Src& s, uint p) {
    uint i = p;
    while (i < s.ce) {
        uint c = uint(s.b[i]);
        if (ws_ascii(c)) {
            i++;
        } else if (c >= 0x80u) {
            uint2 d = dec(s, i);
            if (!ws_cp(d.x)) break;
            i += d.y;
        } else {
            break;
        }
    }
    return mk(K_SKIP, i, 0u, 0u);
}

inline Tok lex_ident(thread const Src& s, uint p, uint name_lo, uint flags) {
    uint i = eat_id_cont(s, p + clen(s, p));
    if (emoji_at(s, i)) return mk_err(LEX_ERR_BAD_IDENT, eat_id_or_emoji(s, i));
    return mk(TK_IDENT, i, flags, name_lo);
}

inline Tok lex_line_comment(thread const Src& s, uint p) {
    uint c2 = rd(s, p + 2u);
    bool doc = c2 == '!' || (c2 == '/' && rd(s, p + 3u) != '/');
    uint i = p + 2u;
    i = find2(s, i, s.ce, '\n', '\n');
    if (!doc) return mk(K_SKIP, i, 0u, 0u);
    return mk(TK_DOC_COMMENT, i, c2 == '!' ? TF_DOC_INNER : 0u, 0u);
}

inline Tok lex_block_comment(thread const Src& s, uint p) {
    uint f = rd(s, p + 2u);
    uint f2 = rd(s, p + 3u);
    uint flags = 0u;
    bool doc = false;
    if (f == '!') {
        doc = true;
        flags = TF_DOC_INNER | TF_DOC_BLOCK;
    } else if (f == '*' && f2 != '*' && f2 != '/') {
        doc = true;
        flags = TF_DOC_BLOCK;
    }
    return from_scan(s, CLS_BLOCK, doc ? TK_DOC_COMMENT : K_SKIP, flags, scan_block(s, p + 2u, 1u));
}

// `r`, `br` or `cr` followed by hashes and a quote. `i0` is the position after the `r`.
inline Tok lex_raw_string(thread const Src& s, uint i0, uint kind) {
    uint i = i0;
    uint n = 0u;
    while (i < s.ce && s.b[i] == '#') {
        n++;
        i++;
    }
    if (i < s.fe && s.b[i] == '"') return from_scan(s, CLS_RAW, kind, 0u, scan_raw(s, i + 1u, n));
    return mk_err(LEX_ERR_RAW_BAD_START, i < s.fe ? i + clen(s, i) : s.fe);
}

__attribute__((always_inline)) inline bool eat_dec(thread const Src& s, thread uint& i) {
    bool any = false;
    while (i < s.ce) {
        uint c = uint(s.b[i]);
        if (c == '_') {
            i++;
        } else if (is_digit(c)) {
            any = true;
            i++;
        } else {
            return any;
        }
    }
    return any;
}

__attribute__((always_inline)) inline bool eat_hex(thread const Src& s, thread uint& i) {
    bool any = false;
    while (i < s.ce) {
        uint c = uint(s.b[i]);
        if (c == '_') {
            i++;
        } else if (is_digit(c) || ((c | 32u) - 97u) < 6u) {
            any = true;
            i++;
        } else {
            return any;
        }
    }
    return any;
}

__attribute__((always_inline)) inline bool eat_exponent(thread const Src& s, thread uint& i) {
    uint c = rd(s, i);
    if (c == '-' || c == '+') i++;
    return eat_dec(s, i);
}

inline Tok lex_number(thread const Src& s, uint p) {
    uint i = p + 1u;
    uint base = 10u;
    bool fin = false, is_float = false, empty_int = false, empty_exp = false;
    if (s.b[p] == '0') {
        uint c = rd(s, i);
        if (c == 'b' || c == 'o') {
            base = c == 'b' ? 2u : 8u;
            i++;
            if (!eat_dec(s, i)) empty_int = fin = true;
        } else if (c == 'x') {
            base = 16u;
            i++;
            if (!eat_hex(s, i)) empty_int = fin = true;
        } else if (is_digit(c) || c == '_') {
            eat_dec(s, i);
        } else if (c != '.' && c != 'e' && c != 'E') {
            fin = true;
        }
    } else {
        eat_dec(s, i);
    }
    if (!fin) {
        uint c = rd(s, i);
        if (c == '.' && rd(s, i + 1u) != '.' && !id_start_at(s, i + 1u)) {
            i++;
            is_float = true;
            if (is_digit(rd(s, i))) {
                eat_dec(s, i);
                uint e = rd(s, i);
                if (e == 'e' || e == 'E') {
                    i++;
                    empty_exp = !eat_exponent(s, i);
                }
            }
        } else if (c == 'e' || c == 'E') {
            i++;
            is_float = true;
            empty_exp = !eat_exponent(s, i);
        }
    }
    uint sstart = i;
    uint se = eat_identifier(s, i);
    uint code = 0u;
    if (is_float) {
        if (empty_exp) code = LEX_ERR_EMPTY_EXPONENT;
        else if (base != 10u) code = LEX_ERR_NONDECIMAL_FLOAT;
    } else if (empty_int) {
        code = LEX_ERR_EMPTY_INT;
    } else if (base == 2u || base == 8u) {
        for (uint k = p + 2u; k < sstart; k++) {
            uint c = uint(s.b[k]);
            if (c != '_' && c - 48u >= base) code = LEX_ERR_BAD_DIGIT;
        }
    }
    if (code != 0u) return mk_err(code, se);
    return mk(is_float ? TK_LIT_FLOAT : TK_LIT_INT, se, 0u, se > sstart ? sstart : NO_SYM);
}

// A quote that is not a lifetime: a character literal. `kind` is TK_LIT_CHAR or TK_LIT_BYTE; `i` follows the quote.
inline Tok lex_char_lit(thread const Src& s, uint kind, uint i) {
    return from_scan(s, CLS_CHAR, kind, 0u, scan_char(s, i));
}

inline Tok lex_quote(thread const Src& s, uint p) {
    uint i = p + 1u;
    uint l1 = clen(s, i);
    bool second_quote = i < s.fe && rd(s, i + l1) == '\'';
    bool starts_with_number = i < s.fe && is_digit(uint(s.b[i]));
    bool can_be_lifetime = !second_quote && i < s.fe && (id_start_at(s, i) || starts_with_number);
    if (!can_be_lifetime) return lex_char_lit(s, TK_LIT_CHAR, i);
    if (s.b[i] == 'r' && rd(s, i + 1u) == '#' && id_start_at(s, i + 2u)) {
        uint e = eat_id_cont(s, i + 2u + clen(s, i + 2u));
        return mk(TK_LIFETIME, e, TF_RAW, i + 2u);
    }
    uint e = eat_id_cont(s, i + l1);
    // `'ab'` is a (too long) character literal; `'a#` is an unknown-prefix lifetime, lexed as a lifetime.
    if (rd(s, e) == '\'') return mk(TK_LIT_CHAR, e + 1u, 0u, NO_SYM);
    if (starts_with_number) return mk_err(LEX_ERR_BAD_LIFETIME, e);
    return mk(TK_LIFETIME, e, 0u, i);
}

inline Tok lex_nonascii(thread const Src& s, uint p) {
    uint2 d = dec(s, p);
    uint k = ucls(s, d.x);
    if (ws_cp(d.x)) return lex_ws(s, p);
    if ((k & 1u) != 0u) return lex_ident(s, p, p, 0u);
    if ((k & 4u) != 0u) return mk_err(LEX_ERR_BAD_IDENT, eat_id_or_emoji(s, p + d.y));
    return mk_err(LEX_ERR_UNKNOWN_CHAR, p + d.y);
}

inline Tok lex_punct(uint c, uint p) {
    uint kind = TK_PUNCT;
    switch (c) {
        case '(': kind = TK_OPEN_PAREN; break;
        case ')': kind = TK_CLOSE_PAREN; break;
        case '[': kind = TK_OPEN_BRACKET; break;
        case ']': kind = TK_CLOSE_BRACKET; break;
        case '{': kind = TK_OPEN_BRACE; break;
        case '}': kind = TK_CLOSE_BRACE; break;
        case ';': case ',': case '.': case '@': case '#': case '~': case '?': case ':': case '$': case '=':
        case '!': case '<': case '>': case '-': case '&': case '|': case '+': case '*': case '/': case '^':
        case '%':
            break;
        default:
            return mk_err(LEX_ERR_UNKNOWN_CHAR, p + 1u);
    }
    return mk(kind, p + 1u, 0u, c);
}

// Lexes the token at `p` (< fe). Whitespace and plain comments come back as K_SKIP.
__attribute__((noinline)) Tok lex_one(thread const Src& s, uint p) {
    uint c = uint(s.b[p]);
    if (c >= 0x80u) return lex_nonascii(s, p);
    if (ws_ascii(c)) return lex_ws(s, p);
    uint c1 = rd(s, p + 1u);
    if (is_digit(c)) return lex_number(s, p);
    if (c == '/') {
        if (c1 == '/') return lex_line_comment(s, p);
        if (c1 == '*') return lex_block_comment(s, p);
        return mk(TK_PUNCT, p + 1u, 0u, c);
    }
    if (c == '"') return from_scan(s, CLS_STR, TK_LIT_STR, 0u, scan_dq(s, p + 1u));
    if (c == '\'') return lex_quote(s, p);
    if (c == 'r') {
        if (c1 == '#' && id_start_at(s, p + 2u)) {
            uint e = eat_id_cont(s, p + 2u + clen(s, p + 2u));
            return mk(TK_IDENT, e, TF_RAW, p + 2u);
        }
        if (c1 == '#' || c1 == '"') return lex_raw_string(s, p + 1u, TK_LIT_RAW_STR);
    } else if (c == 'b') {
        if (c1 == '\'') return lex_char_lit(s, TK_LIT_BYTE, p + 2u);
        if (c1 == '"') return from_scan(s, CLS_STR, TK_LIT_BYTE_STR, 0u, scan_dq(s, p + 2u));
        uint c2 = rd(s, p + 2u);
        if (c1 == 'r' && (c2 == '"' || c2 == '#')) return lex_raw_string(s, p + 2u, TK_LIT_RAW_BYTE_STR);
    } else if (c == 'c') {
        if (c1 == '"') return from_scan(s, CLS_STR, TK_LIT_C_STR, 0u, scan_dq(s, p + 2u));
        uint c2 = rd(s, p + 2u);
        if (c1 == 'r' && (c2 == '"' || c2 == '#')) return lex_raw_string(s, p + 2u, TK_LIT_RAW_C_STR);
    }
    if (id_start_ascii(c)) return lex_ident(s, p, p, 0u);
    return lex_punct(c, p);
}
