// Native steps of the parser machine: terminal access, path scanning, lookahead predicates, operator decoding and
// statement/path classification. Everything here only reads tokens; it never creates nodes.

inline uint cls_at(device const uchar* cls, uint p, uint end) { return p < end ? uint(cls[p]) : C_EOF; }
inline uint glue(uint c) { return (c < C_COLONCOLON || c > C_ELLIPSIS) ? 1u : (c >= C_DOTDOTEQ ? 3u : 2u); }
inline bool in_set(threadgroup const uint* sets, uint s, uint c) { return ((sets[(s << 2) + (c >> 5)] >> (c & 31u)) & 1u) != 0u; }
inline bool is_open_c(uint c) { return c == C_LPAREN || c == C_LBRACK || c == C_LBRACE; }
inline bool is_close_c(uint c) { return c == C_RPAREN || c == C_RBRACK || c == C_RBRACE; }

// Position after the matching `>` of the `<` at p (generic argument lists contain no unbalanced `>` apart from the
// `>` of `->`, which the classifier folded into a glued terminal). Returns p of the stopper on failure.
// The scans here and in parse_split.metal charge every step to the unit's fuel `gf` (docs/GPU-SAFETY.md) and stop when
// it is out: the pool is then empty, which fails the parse, so what they return no longer matters.
__attribute__((always_inline)) inline uint skip_angles(device const uchar* cls, device const uint* tm, uint p, uint end, thread GpuFuel& gf) {
    uint depth = 0;
    for (;;) {
        if (!fuel_take(gf)) return p;
        uint c = cls_at(cls, p, end);
        if (c == C_EOF || c == C_SEMI || is_close_c(c)) return p;
        if (c == C_LT) depth++;
        else if (c == C_GT) { depth--; if (depth == 0) return p + 1; }
        else if (is_open_c(c)) p = tm[p];
        p += glue(c);
    }
}

// End of a path starting at p: [`::`] seg (`::` seg | `::<..>`)* or a qualified `<..>::seg...`.
__attribute__((always_inline)) inline uint path_end(device const uchar* cls, device const uint* tm, threadgroup const uint* sets, uint p, uint end,
                     thread GpuFuel& gf) {
    uint c = cls_at(cls, p, end);
    if (c == C_LT) { p = skip_angles(cls, tm, p, end, gf); if (cls_at(cls, p, end) != C_COLONCOLON) return p; p += 2; }
    else if (c == C_COLONCOLON) p += 2;
    for (;;) {
        if (!fuel_take(gf)) return p;
        if (!in_set(sets, SETID_PATHSEG, cls_at(cls, p, end))) return p;
        p++;
        if (cls_at(cls, p, end) != C_COLONCOLON) return p;
        uint c2 = cls_at(cls, p + 2, end);
        if (c2 == C_LT) {
            p = skip_angles(cls, tm, p + 2, end, gf);
            if (cls_at(cls, p, end) == C_COLONCOLON) { p += 2; continue; }
            return p;
        }
        if (!in_set(sets, SETID_PATHSEG, c2)) return p;
        p += 2;
    }
}

// Does an item start at the (attribute-free) terminal at p? Mirrors rustc's statement-level item detection.
inline bool item_at(device const uchar* cls, threadgroup const uint* sets, uint p, uint end) {
    uint c0 = cls_at(cls, p, end), c1 = cls_at(cls, p + 1, end);
    switch (c0) {
        case C_KW_PUB: case C_KW_FN: case C_KW_STRUCT: case C_KW_ENUM: case C_KW_TRAIT: case C_KW_IMPL: case C_KW_TYPE:
        case C_KW_MOD: case C_KW_EXTERN: case C_KW_MACRO: case C_KW_FINAL:
            return true;
        case C_KW_USE: {
            // Not `use || ..` / `use move |x| ..` (ergonomic_clones closures, rustc's `is_use_closure`).
            uint d = (c1 == C_KW_MOVE || c1 == C_KW_ASYNC) ? cls_at(cls, p + 2, end) : c1;
            return d != C_PIPE;
        }
        case C_REUSE:
            // Fn delegation: `reuse path ..` (not `reuse::..`, a macro path) or `reuse impl ..` (rustc's `is_reuse_item`).
            return (in_set(sets, SETID_PATHSEG, c1) || c1 == C_LT || c1 == C_KW_IMPL);
        case C_KW_STATIC:
            return c1 == C_KW_MUT || c1 == C_UNDERSCORE || in_set(sets, SETID_PATHSEG, c1);
        case C_KW_UNION: return in_set(sets, SETID_PATHSEG, c1);
        case C_KW_AUTO: return c1 == C_KW_TRAIT;
        case C_KW_DEFAULT:
            return c1 == C_KW_FN || c1 == C_KW_UNSAFE || c1 == C_KW_IMPL || c1 == C_KW_CONST || c1 == C_KW_TYPE ||
                   c1 == C_KW_ASYNC || c1 == C_KW_EXTERN || c1 == C_KW_STATIC;
        case C_KW_SAFE: return c1 == C_KW_FN || c1 == C_KW_STATIC || c1 == C_KW_UNSAFE || c1 == C_KW_EXTERN;
        case C_KW_CONST: {
            if (c1 == C_LBRACE || c1 == C_KW_STATIC || c1 == C_KW_MOVE || c1 == C_PIPE) return false;
            if (c1 == C_KW_ASYNC) { uint c2 = cls_at(cls, p + 2, end); return c2 == C_KW_UNSAFE || c2 == C_KW_EXTERN || c2 == C_KW_FN; }
            return true;
        }
        case C_KW_UNSAFE: return c1 != C_LBRACE;
        case C_KW_ASYNC: return c1 == C_KW_UNSAFE || c1 == C_KW_EXTERN || c1 == C_KW_FN;
        case C_KW_GEN: return c1 == C_KW_FN || c1 == C_KW_UNSAFE || c1 == C_KW_ASYNC || c1 == C_KW_EXTERN || c1 == C_KW_CONST;
        default: return false;
    }
}

// Statement classification (see X_STMT_KIND).
__attribute__((always_inline)) inline uint stmt_kind(device const uchar* cls, device const uint* tm, threadgroup const uint* sets, uint pos, uint end,
                      thread GpuFuel& gf) {
    uint p = pos;
    for (;;) {
        if (!fuel_take(gf)) return 0;
        uint c = cls_at(cls, p, end);
        if (c == C_DOC_OUTER) { p++; continue; }
        if (c == C_HASH && cls_at(cls, p + 1, end) == C_LBRACK) { p = tm[p + 1] + 1; continue; }
        break;
    }
    uint c0 = cls_at(cls, p, end);
    if (c0 == C_SEMI) return 3;
    if (c0 == C_KW_LET) return 1;
    if (c0 == C_KW_SUPER && cls_at(cls, p + 1, end) == C_KW_LET) return 5;
    if (item_at(cls, sets, p, end)) return 2;
    if (in_set(sets, SETID_PATHSEG, c0) || c0 == C_COLONCOLON) {
        uint c1 = cls_at(cls, p + 1, end);
        if (c1 == C_BANG || c1 == C_COLONCOLON || c0 == C_COLONCOLON) {
            uint q = path_end(cls, tm, sets, p, end, gf);
            if (cls_at(cls, q, end) == C_BANG) {
                uint d = cls_at(cls, q + 1, end);
                if (in_set(sets, SETID_PATHSEG, d) || d == C_KW_TRY) return 2;   // `name! ident`: item macro
                if (is_open_c(d)) {
                    uint a = tm[q + 1] + 1;
                    uint ca = cls_at(cls, a, end);
                    if (d == C_LBRACE) return (ca == C_DOT || ca == C_QUESTION) ? 0u : 4u;
                    return ca == C_SEMI ? 4u : 0u;
                }
            }
        }
    }
    return 0;
}

// Path expression classification (see X_PATH_KIND).
__attribute__((always_inline)) inline uint path_kind(device const uchar* cls, device const uint* tm, threadgroup const uint* sets, uint pos, uint end,
                      uint ctx, thread GpuFuel& gf) {
    uint c0 = cls_at(cls, pos, end), c1 = cls_at(cls, pos + 1, end);
    if (in_set(sets, SETID_PATHSEG, c0) && c1 != C_COLONCOLON && c1 != C_BANG && c1 != C_LBRACE) return 0;
    uint q = path_end(cls, tm, sets, pos, end, gf);
    uint c = cls_at(cls, q, end);
    if (c == C_BANG && is_open_c(cls_at(cls, q + 1, end))) return 1;
    if (c == C_LBRACE && (ctx & CTX_NOSTRUCT) == 0u) return 2;
    return 0;
}

__attribute__((always_inline)) inline bool lookahead(uint sub, uint setid, device const uchar* cls, device const uint* tm, threadgroup const uint* sets,
                      uint pos, uint end, uint ctx, uint blkpos, thread GpuFuel& gf) {
    uint c0 = cls_at(cls, pos, end);
    switch (sub) {
        case X_AFTER_PATH: return in_set(sets, setid, cls_at(cls, path_end(cls, tm, sets, pos, end, gf), end));
        case X_RANGE: {
            uint p = pos;
            uint c = c0;
            if (c == C_MINUS) { p++; c = cls_at(cls, p, end); }
            if (c >= C_LIT_INT && c <= C_LIT_OTHER) p++;
            else if (c == C_LT || c == C_COLONCOLON || in_set(sets, SETID_PATHSEG, c)) {
                uint q = path_end(cls, tm, sets, p, end, gf);
                if (q == p) return false;
                p = q;
            } else return false;
            return in_set(sets, SETID_RANGE_OPS, cls_at(cls, p, end));
        }
        case X_PIPE: {
            for (uint p = pos; p < end;) {
                if (!fuel_take(gf)) return false;
                uint c = cls[p];
                if (c == C_PIPE) return true;
                if (c == C_COMMA || c == C_EQ || c == C_FATARROW || c == C_KW_IF || c == C_COLON || c == C_SEMI ||
                    c == C_KW_IN) return false;
                if (is_open_c(c)) p = tm[p];
                p += glue(c);
            }
            return false;
        }
        case X_ASSOC: {
            uint p = pos + 1;
            uint c = cls_at(cls, p, end);
            if (c == C_LT) { p = skip_angles(cls, tm, p, end, gf); c = cls_at(cls, p, end); }
            else if (c == C_LPAREN && cls_at(cls, p + 1, end) == C_DOTDOT && tm[p] == p + 3) {
                return cls_at(cls, p + 4, end) == C_COLON;   // `method(..): Bounds` (return-type notation)
            }
            return c == C_EQ || c == C_COLON;
        }
        case X_SELF_PARAM: {
            uint p = pos;
            if (c0 == C_AMP) {
                p++;
                if (cls_at(cls, p, end) == C_LIFETIME) p++;
                uint pn = cls_at(cls, p + 1, end);
                if (cls_at(cls, p, end) == C_PIN && (pn == C_KW_MUT || pn == C_KW_CONST)) p += 2;   // `&pin mut self`
                else if (cls_at(cls, p, end) == C_KW_MUT) p++;
            } else if (c0 == C_KW_MUT) p++;
            if (cls_at(cls, p, end) != C_KW_SELF_LOWER) return false;
            uint c = cls_at(cls, p + 1, end);
            return c == C_COMMA || c == C_COLON || c == C_EOF;
        }
        case X_VIS_PAREN: {
            if (cls_at(cls, pos + 1, end) != C_LPAREN) return false;
            uint m = tm[pos + 1];
            uint c1 = cls_at(cls, pos + 2, end);
            if (c1 == C_KW_IN) return true;
            return m == pos + 3 && (c1 == C_KW_CRATE || c1 == C_KW_SELF_LOWER || c1 == C_KW_SUPER);
        }
        case X_AFTER_FOR: {
            if (cls_at(cls, pos + 1, end) != C_LT) return false;
            return in_set(sets, setid, cls_at(cls, skip_angles(cls, tm, pos + 1, end, gf), end));
        }
        case X_RANGE_RHS: return in_set(sets, setid, c0) && !((ctx & CTX_NOSTRUCT) != 0u && c0 == C_LBRACE);
        case X_BLKDONE: return pos == blkpos;
        case X_MACRO_PATH: {
            uint q = path_end(cls, tm, sets, pos, end, gf);
            return cls_at(cls, q, end) == C_BANG && is_open_c(cls_at(cls, q + 1, end));
        }
        case X_PARAM_COLON: {
            for (uint p = pos; p < end;) {
                if (!fuel_take(gf)) return false;
                uint c = cls[p];
                if (c == C_COLON) return true;
                if (c == C_COMMA) return false;
                if (c == C_LT) {
                    uint q = skip_angles(cls, tm, p, end, gf);
                    if (q <= p) return false;
                    p = q;
                    continue;
                }
                if (is_open_c(c)) p = tm[p];
                p += glue(c);
            }
            return false;
        }
        case X_INLINE: return (ctx & CTX_INLINE) != 0u;
        default: return false;
    }
}

// ---- binary operators -------------------------------------------------------------------------------------------

struct BinOp { uint kind; uint flags; uint len; uint lp; uint rp; };

// The binary operator (or `as`, `..`, `..=`, assignment) at pos. Multi-character operators are built from
// single-character terminals that are JOINT. kind == 0: no operator here.
inline BinOp binop_decode(device const uchar* cls, device const uchar* tf, uint pos, uint end) {
    BinOp r; r.kind = 0; r.flags = 0; r.len = 1; r.lp = 0; r.rp = 0;
    uint c0 = cls_at(cls, pos, end);
    if (c0 == C_EOF) return r;
    bool j0 = (tf[pos] & TF_JOINT) != 0;
    uint c1 = j0 ? cls_at(cls, pos + 1, end) : uint(C_EOF);
#define BOP(K, F, L, LP, RP) { r.kind = (K); r.flags = (F); r.len = (L); r.lp = (LP); r.rp = (RP); }
#define ARITH(OP, LP) if (c1 == C_EQ) BOP(K_E_ASSIGN_OP, OP, 2, 2, 2) else BOP(K_E_BINARY, OP, 1, LP, (LP) + 1)
    switch (c0) {
        case C_PLUS: ARITH(BIN_ADD, 11) break;
        case C_MINUS: ARITH(BIN_SUB, 11) break;
        case C_STAR: ARITH(BIN_MUL, 12) break;
        case C_SLASH: ARITH(BIN_DIV, 12) break;
        case C_PERCENT: ARITH(BIN_REM, 12) break;
        case C_CARET: ARITH(BIN_BITXOR, 8) break;
        case C_AMP:
            if (c1 == C_AMP) BOP(K_E_BINARY, BIN_AND, 2, 5, 6) else { ARITH(BIN_BITAND, 9) }
            break;
        case C_PIPE:
            if (c1 == C_PIPE) BOP(K_E_BINARY, BIN_OR, 2, 4, 5) else { ARITH(BIN_BITOR, 7) }
            break;
        case C_LT: case C_GT: {
            bool lt = c0 == C_LT;
            if (c1 == c0) {
                uint c2 = (tf[pos + 1] & TF_JOINT) != 0 ? cls_at(cls, pos + 2, end) : uint(C_EOF);
                if (c2 == C_EQ) BOP(K_E_ASSIGN_OP, lt ? BIN_SHL : BIN_SHR, 3, 2, 2)
                else BOP(K_E_BINARY, lt ? BIN_SHL : BIN_SHR, 2, 10, 11)
            } else if (c1 == C_EQ) BOP(K_E_BINARY, lt ? BIN_LE : BIN_GE, 2, 6, 7)
            else BOP(K_E_BINARY, lt ? BIN_LT : BIN_GT, 1, 6, 7)
            break;
        }
        case C_EQ:
            if (c1 == C_EQ) BOP(K_E_BINARY, BIN_EQ, 2, 6, 7) else BOP(K_E_ASSIGN, 0, 1, 2, 2)
            break;
        case C_BANG: if (c1 == C_EQ) BOP(K_E_BINARY, BIN_NE, 2, 6, 7) break;
        case C_DOTDOT: BOP(K_E_RANGE, F_RANGE_LO, 2, 3, 4) break;
        case C_DOTDOTEQ: BOP(K_E_RANGE, F_RANGE_LO | F_RANGE_INCL, 3, 3, 4) break;
        case C_KW_AS: BOP(K_E_CAST, 0, 1, 13, 14) break;
        default: break;
    }
#undef ARITH
#undef BOP
    return r;
}
