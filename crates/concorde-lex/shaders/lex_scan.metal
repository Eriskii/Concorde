// Scanners for the constructs that can run past the end of a chunk: strings, block comments, raw strings and
// character literals. Each is a port of the matching rustc_lexer loop, with one addition: reaching the chunk end
// `ce` (just after a newline, before EOF) stops the scan with ST_CROSS so the next chunk can resume it.

constant uint ST_DONE = 0u;
constant uint ST_UNTERM = 1u;
constant uint ST_CROSS = 2u;

// Lexer state at a chunk start, and which scanner resumes it.
constant uint CLS_CLEAN = 0u;
constant uint CLS_STR = 1u;
constant uint CLS_BLOCK = 2u;
constant uint CLS_RAW = 3u;
constant uint CLS_CHAR = 4u;

struct Scan {
    uint st;   // ST_*
    uint pos;  // DONE: just past the closing delimiter. UNTERM: where the token ends. CROSS: the chunk end.
    uint cnt;  // BLOCK: nesting depth. RAW: number of hashes.
};

inline Scan scan_done(uint pos, uint cnt) {
    Scan r;
    r.st = ST_DONE;
    r.pos = pos;
    r.cnt = cnt;
    return r;
}

// Called when a scan reached `ce`: a chunk crossing, or EOF for the last chunk of a file.
inline Scan scan_stop(thread const Src& s, uint i, uint cnt) {
    Scan r;
    r.cnt = cnt;
    if (s.ce < s.fe) {
        r.st = ST_CROSS;
        r.pos = i;
    } else {
        r.st = ST_UNTERM;
        r.pos = s.fe;
    }
    return r;
}

// Body of a double-quoted string from `i`. A backslash only protects a following backslash or quote.
__attribute__((noinline)) Scan scan_dq(thread const Src& s, uint i) {
    while (true) {
        i = find2(s, i, s.ce, '"', '\\');
        if (i >= s.ce) return scan_stop(s, i, 0u);
        uint c = uint(s.b[i]);
        i++;
        if (c == '"') return scan_done(i, 0u);
        uint n = rd(s, i);
        if (n == '\\' || n == '"') i++;
    }
}

// Block comment body from `i` at nesting depth `depth` (>= 1).
__attribute__((noinline)) Scan scan_block(thread const Src& s, uint i, uint depth) {
    while (true) {
        i = find2(s, i, s.ce, '/', '*');
        if (i >= s.ce) return scan_stop(s, i, depth);
        uint c = uint(s.b[i]);
        i++;
        if (c == '/' && rd(s, i) == '*') {
            i++;
            depth++;
        } else if (c == '*' && rd(s, i) == '/') {
            i++;
            depth--;
            if (depth == 0u) return scan_done(i, 0u);
        }
    }
}

// Raw string body from `i`, terminated by a quote and `n` hashes. Extra hashes after the terminator stay out.
__attribute__((noinline)) Scan scan_raw(thread const Src& s, uint i, uint n) {
    while (true) {
        i = find2(s, i, s.ce, '"', '"');
        if (i >= s.ce) return scan_stop(s, i, n);
        i++;
        uint h = 0u;
        while (h < n && i < s.ce && s.b[i] == '#') {
            h++;
            i++;
        }
        if (h == n) return scan_done(i, n);
    }
}

// The multi-character loop of rustc_lexer's `single_quoted_string`, with `i` at the next character to examine.
__attribute__((noinline)) Scan scan_char_loop(thread const Src& s, uint i) {
    while (true) {
        if (i >= s.ce) return scan_stop(s, i, 0u);
        uint c = uint(s.b[i]);
        if (c == '\'') return scan_done(i + 1u, 0u);
        if (c == '/') {
            Scan r = scan_done(i, 0u);
            r.st = ST_UNTERM;
            return r;
        }
        if (c == '\n' && rd(s, i + 1u) != '\'') {
            Scan r = scan_done(i, 0u);
            r.st = ST_UNTERM;
            return r;
        }
        i += (c == '\\') ? 2u : 1u;
    }
}

// rustc_lexer's `single_quoted_string`, with `i` at the first character after the opening quote.
__attribute__((noinline)) Scan scan_char(thread const Src& s, uint i) {
    if (i < s.fe) {
        uint l = clen(s, i);
        // A one-character literal. Not when its closing quote would sit past the chunk end (`'\n'` split across
        // lines): the loop below crosses the boundary instead.
        if (s.b[i] != '\\' && rd(s, i + l) == '\'' && i + l < s.ce) return scan_done(i + l + 1u, 0u);
    }
    return scan_char_loop(s, i);
}

// Resumes the scan in state `cls` at the start of a chunk.
inline Scan scan_resume(thread const Src& s, uint cls, uint cnt, uint i) {
    switch (cls) {
        case CLS_STR: return scan_dq(s, i);
        case CLS_BLOCK: return scan_block(s, i, cnt);
        case CLS_RAW: return scan_raw(s, i, cnt);
        default: return scan_char_loop(s, i);
    }
}
