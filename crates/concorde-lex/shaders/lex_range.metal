// Lexes one chunk: resumes a token that crossed in from the previous chunk, then lexes tokens until the chunk end.

// Where tokens go. With `on == false` the range is only counted.
struct Emit {
    device uchar* kind;
    device uchar* flags;
    device uint* lo;
    device uint* hi;
    device uint* aux;
    uint base;  // index of the first token of this chunk
    uint cap;   // token buffer capacity; tokens at or past it are dropped (the host sees the overflow in `status`)
    bool on;
};

// Lexer state at a chunk boundary: x.x = cls | ckind << 8 | flags << 16, x.y = depth or hash count, x.z = token start.
inline uint4 pack_state(uint cls, uint ckind, uint flags, uint cnt, uint lo) {
    return uint4(cls | (ckind << 8) | (flags << 16), cnt, lo, 0u);
}

struct RangeResult {
    uint count;
    uint4 exit;
};

inline void emit_tok(thread const Src& s, thread const Emit& e, uint idx, uint lo, thread const Tok& t) {
    if (!e.on) return;
    uint flags = t.flags;
    if (t.kind == TK_PUNCT && punct_start(s, t.end)) flags |= TF_JOINT;
    uint j = e.base + idx;
    if (j >= e.cap) return;
    e.kind[j] = uchar(t.kind);
    e.flags[j] = uchar(flags);
    e.lo[j] = lo;
    e.hi[j] = t.end;
    e.aux[j] = t.aux;
}

inline RangeResult lex_range(thread const Src& s, thread const Emit& e, uint4 st, uint p) {
    RangeResult out;
    out.count = 0u;
    out.exit = uint4(0u);
    uint cnt = 0u;
    uint cls = st.x & 0xFFu;
    if (cls != CLS_CLEAN) {
        uint ckind = (st.x >> 8) & 0xFFu;
        uint flags = (st.x >> 16) & 0xFFu;
        Scan r = scan_resume(s, cls, st.y, p);
        if (r.st == ST_CROSS) {
            out.exit = pack_state(cls, ckind, flags, r.cnt, st.z);
            return out;
        }
        Tok t = finish(s, cls, ckind, flags, r);
        if (t.kind != K_SKIP) {
            emit_tok(s, e, cnt, st.z, t);
            cnt++;
        }
        p = t.end;
    }
    while (p < s.ce) {
        Tok t = lex_one(s, p);
        if (t.kind == K_CROSS) {
            out.exit = pack_state(t.cls, t.ckind, t.flags, t.cnt, p);
            out.count = cnt;
            return out;
        }
        if (t.kind != K_SKIP) {
            emit_tok(s, e, cnt, p, t);
            cnt++;
        }
        p = t.end;
    }
    out.count = cnt;
    return out;
}

// Where lexing of a file starts: after a UTF-8 BOM, and after a shebang line. `s.ce` bounds how far the prologue may
// scan; sets `fuel_hit` if the prologue runs past `s.ce` before the file ends.
__attribute__((always_inline)) inline uint file_prologue(thread const Src& s, uint a, thread bool& fuel_hit) {
    uint p = a;
    if (a + 3u <= s.fe && s.b[a] == 0xEFu && s.b[a + 1u] == 0xBBu && s.b[a + 2u] == 0xBFu) p += 3u;
    if (rd(s, p) == '#' && rd(s, p + 1u) == '!') {
        // Not a shebang if the first token after `#!` (skipping whitespace and plain comments) is `[`.
        uint i = p + 2u;
        bool bracket = false;
        while (i < s.ce) {
            Tok t = lex_one(s, i);
            if (t.kind == K_CROSS) {
                fuel_hit = true;
                return p;
            }
            if (t.kind == K_SKIP) {
                i = t.end;
                continue;
            }
            bracket = t.kind == TK_OPEN_BRACKET;
            break;
        }
        if (i >= s.ce && s.ce < s.fe) {
            fuel_hit = true;
            return p;
        }
        if (!bracket) {
            p = find2(s, p + 2u, s.ce, '\n', '\n');
            if (p >= s.ce && s.ce < s.fe) fuel_hit = true;
        }
    }
    return p;
}
