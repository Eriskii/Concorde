// Shared by the concorde-expand kernels. Constants come from `isa::msl_defs()`.
#include <metal_stdlib>
using namespace metal;

constant uint NONE = 0xFFFFFFFFu;

// Token arrays read by the recognizers; `end` bounds every read (the end of the invocation arguments).
struct Rec {
    device const uchar* kind;
    device const uchar* flags;
    device const uint* aux;
    uint end;
};

inline uint rk(thread const Rec& r, uint i) { return i < r.end ? uint(r.kind[i]) : 255u; }
inline bool rkw(thread const Rec& r, uint i, uint s) {
    return i < r.end && r.kind[i] == K_IDENT && r.aux[i] == s && (r.flags[i] & F_RAW) == 0;
}
inline bool rident(thread const Rec& r, uint i) { return rk(r, i) == K_IDENT; }
inline bool rp(thread const Rec& r, uint i, uint c) { return i < r.end && r.kind[i] == K_PUNCT && r.aux[i] == c; }
inline bool rjoint(thread const Rec& r, uint i) { return i < r.end && (r.flags[i] & F_JOINT) != 0; }
inline bool rp2(thread const Rec& r, uint i, uint a, uint b) { return rp(r, i, a) && rjoint(r, i) && rp(r, i + 1, b); }
inline bool is_open_k(uint k) { return k == K_OPEN_PAREN || k == K_OPEN_BRACKET || k == K_OPEN_BRACE; }
inline bool is_close_k(uint k) { return k == K_CLOSE_PAREN || k == K_CLOSE_BRACKET || k == K_CLOSE_BRACE; }
inline bool is_lit_k(uint k) { return k >= K_LIT_INT && k <= 11u; }
inline bool ropen(thread const Rec& r, uint i) { return is_open_k(rk(r, i)); }
inline bool rlit(thread const Rec& r, uint i) { return is_lit_k(rk(r, i)); }
inline bool rlifetime(thread const Rec& r, uint i) { return rk(r, i) == K_LIFETIME; }

// Index of the delimiter closing the group opened at `pos`, or `end`.
inline uint group_end(thread const Rec& r, uint pos, uint end) {
    int depth = 0;
    for (uint i = pos; i < end; i++) {
        uint k = r.kind[i];
        if (is_open_k(k)) {
            depth++;
        } else if (is_close_k(k)) {
            depth--;
            if (depth == 0) return i;
        }
    }
    return end;
}
inline uint rge(thread const Rec& r, uint i) { return group_end(r, i, r.end); }
inline uint after_group(thread const Rec& r, uint i) {
    uint c = rge(r, i);
    return c >= r.end ? NONE : c + 1;
}

// Number of tokens of the glued operator at `pos` (rustc's gluing rules).
inline uint glue_len(thread const Rec& r, uint pos, uint end) {
    if (r.kind[pos] != K_PUNCT || (r.flags[pos] & F_JOINT) == 0 || pos + 1 >= end || r.kind[pos + 1] != K_PUNCT) return 1;
    uint a = r.aux[pos] & 255u, b = r.aux[pos + 1] & 255u;
    bool two = false;
    switch (a) {
        case '=': two = (b == '=' || b == '>'); break;
        case '!': two = (b == '='); break;
        case '<': two = (b == '=' || b == '<' || b == '-'); break;
        case '>': two = (b == '=' || b == '>'); break;
        case '-': two = (b == '>' || b == '='); break;
        case '&': two = (b == '&' || b == '='); break;
        case '|': two = (b == '|' || b == '='); break;
        case '.': two = (b == '.'); break;
        case ':': two = (b == ':'); break;
        case '+': case '*': case '/': case '%': case '^': two = (b == '='); break;
        default: break;
    }
    if (!two) return 1;
    if ((r.flags[pos + 1] & F_JOINT) != 0 && pos + 2 < end && r.kind[pos + 2] == K_PUNCT) {
        uint c = r.aux[pos + 2] & 255u;
        if ((a == '<' && b == '<' && c == '=') || (a == '>' && b == '>' && c == '=') || (a == '.' && b == '.' && c == '.') ||
            (a == '.' && b == '.' && c == '='))
            return 3;
    }
    return 2;
}

// Text of a token (literals): base source or the synthesized extension.
struct Text {
    device const uchar* src;
    device const uchar* ext;
};
inline bool text_eq(thread const Text& t, uint lo1, uint hi1, uint lo2, uint hi2) {
    if (hi1 - lo1 != hi2 - lo2) return false;
    uint n = hi1 - lo1;
    for (uint k = 0; k < n; k++) {
        uchar a = lo1 >= EXT_BASE ? t.ext[lo1 - EXT_BASE + k] : t.src[lo1 + k];
        uchar b = lo2 >= EXT_BASE ? t.ext[lo2 - EXT_BASE + k] : t.src[lo2 + k];
        if (a != b) return false;
    }
    return true;
}
