// Token classification and token-tree (delimiter) matching. Small, independent kernels.
// Matching: exclusive scan of +1/-1 gives the depth; a fanout-32 min tree then finds, for every open delimiter,
// the first later token whose depth is lower, which is its closing delimiter. No sort, no atomics, deterministic.

inline uint punct_class(uint ch) {
    switch (ch) {
        case '+': return C_PLUS;   case '-': return C_MINUS;  case '*': return C_STAR;  case '/': return C_SLASH;
        case '%': return C_PERCENT; case '^': return C_CARET; case '!': return C_BANG;  case '&': return C_AMP;
        case '|': return C_PIPE;   case '=': return C_EQ;     case '<': return C_LT;    case '>': return C_GT;
        case '@': return C_AT;     case '.': return C_DOT;    case ',': return C_COMMA; case ';': return C_SEMI;
        case ':': return C_COLON;  case '#': return C_HASH;   case '$': return C_DOLLAR; case '?': return C_QUESTION;
        case '~': return C_TILDE;
        default: return C_PUNCT_OTHER;
    }
}

// Character of token `i` if it is a punct that is JOINT to the next token, else 0.
inline uint joint_punct(device const uchar* kind, device const uchar* flags, device const uint* aux, uint i) {
    return (kind[i] == TK_PUNCT && (flags[i] & TF_JOINT)) ? aux[i] : 0u;
}

kernel void syn_classify(
    device const uchar* kind  [[buffer(0)]],
    device const uchar* flags [[buffer(1)]],
    device const uint*  aux   [[buffer(2)]],
    device uchar*       cls   [[buffer(3)]],
    constant uint&      n     [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint k = kind[i];
    uint c = C_ERROR;
    switch (k) {
        case TK_IDENT: {
            // An older edition's keyword (`TF_WEAK`) is an identifier; its `dyn` is `C_DYN_2015`.
            uint a = aux[i], f = flags[i];
            bool kw = a < C_FIRST_DYNAMIC_SYM && !(f & TF_RAW);
            c = !kw ? C_IDENT : !(f & TF_WEAK) ? a : (a == C_KW_DYN) ? C_DYN_2015 : C_IDENT;
            // The contextual keywords among the pre-seeded names (`contextual_class` in cpu/classify.rs).
            if (!(f & TF_RAW) && a == SYM_S_REUSE) c = C_REUSE;
            if (!(f & TF_RAW) && a == SYM_S_PIN) c = C_PIN;
            if (!(f & TF_RAW) && a == SYM_S_K) c = C_KW_BUILTIN;
            break;
        }
        case TK_LIFETIME: c = C_LIFETIME; break;
        case TK_LIT_INT: c = C_LIT_INT; break;
        case TK_LIT_FLOAT: c = C_LIT_FLOAT; break;
        case TK_LIT_CHAR: c = C_LIT_CHAR; break;
        case TK_LIT_BYTE: c = C_LIT_BYTE; break;
        case TK_LIT_STR: case TK_LIT_RAW_STR: c = C_LIT_STR; break;
        case TK_LIT_BYTE_STR: case TK_LIT_C_STR: case TK_LIT_RAW_BYTE_STR: case TK_LIT_RAW_C_STR: c = C_LIT_OTHER; break;
        case TK_OPEN_PAREN: c = C_LPAREN; break;
        case TK_CLOSE_PAREN: c = C_RPAREN; break;
        case TK_OPEN_BRACKET: c = C_LBRACK; break;
        case TK_CLOSE_BRACKET: c = C_RBRACK; break;
        case TK_OPEN_BRACE: c = C_LBRACE; break;
        case TK_CLOSE_BRACE: c = C_RBRACE; break;
        case TK_DOC_COMMENT: c = (flags[i] & TF_DOC_INNER) ? C_DOC_INNER : C_DOC_OUTER; break;
        case TK_PUNCT: {
            uint ch = aux[i];
            c = punct_class(ch);
            uint p1 = i >= 1 ? joint_punct(kind, flags, aux, i - 1) : 0u;
            uint p2 = (p1 != 0 && i >= 2) ? joint_punct(kind, flags, aux, i - 2) : 0u;
            uint n1 = 0, n2 = 0;
            if ((flags[i] & TF_JOINT) && i + 1 < n && kind[i + 1] == TK_PUNCT) {
                n1 = aux[i + 1];
                if ((flags[i + 1] & TF_JOINT) && i + 2 < n && kind[i + 2] == TK_PUNCT) n2 = aux[i + 2];
            }
            if (ch == ':') {
                uint r = 0;
                for (uint t = 1; t <= 3 && i >= t; t++) {
                    if (joint_punct(kind, flags, aux, i - t) == ':') r++; else break;
                }
                if (r & 1u) c = C_GLUE2; else if (n1 == ':') c = C_COLONCOLON;
            } else if (ch == '-') {
                if (n1 == '>') c = C_ARROW;
            } else if (ch == '=') {
                if (p1 == '.' && p2 == '.') c = C_GLUE2; else if (n1 == '>') c = C_FATARROW;
            } else if (ch == '>') {
                if (p1 == '-' || p1 == '=') c = C_GLUE2;
            } else if (ch == '.') {
                if (p1 == '.') c = C_GLUE2;
                else if (n1 == '.') c = (n2 == '.') ? C_ELLIPSIS : ((n2 == '=') ? C_DOTDOTEQ : C_DOTDOT);
            }
            break;
        }
        default: break;
    }
    cls[i] = (uchar)c;
}

inline bool is_open(uint c) { return c == C_LPAREN || c == C_LBRACK || c == C_LBRACE; }
inline bool is_close(uint c) { return c == C_RPAREN || c == C_RBRACK || c == C_RBRACE; }

// dep[i] = +1 / -1 / 0 (wrapping u32) for i < n, dep[n] = 0 (so the scan has n + 1 entries).
kernel void syn_tree_delta(
    device const uchar* cls [[buffer(0)]],
    device uint*        dep [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i > n) return;
    uint d = 0;
    if (i < n) { uint c = cls[i]; d = is_open(c) ? 1u : (is_close(c) ? 0xFFFFFFFFu : 0u); }
    dep[i] = d;
}

// file_tok[f] = first token of file f (lower bound of file_start[f] in lo[]), f in 0..=n_files; file_err[f] = NONE.
kernel void syn_files_init(
    device const uint* lo         [[buffer(0)]],
    device const uint* file_start [[buffer(1)]],
    device uint*       file_tok   [[buffer(2)]],
    device uint*       file_err   [[buffer(3)]],
    constant uint&     n          [[buffer(4)]],
    constant uint&     n_files    [[buffer(5)]],
    uint f [[thread_position_in_grid]]
) {
    if (f > n_files) return;
    uint target = file_start[f], a = 0, b = n;
    while (a < b) { uint mid = (a + b) >> 1; if (lo[mid] < target) a = mid + 1; else b = mid; }
    file_tok[f] = a;
    if (f < n_files) file_err[f] = NONE;
}

// A file whose delimiters do not balance. Real unmatched-delimiter errors have smaller values (bit 31 clear).
kernel void syn_files_balance(
    device const uint*   dep      [[buffer(0)]],
    device const uint*   file_tok [[buffer(1)]],
    device atomic_uint*  file_err [[buffer(2)]],
    constant uint&       n_files  [[buffer(3)]],
    uint f [[thread_position_in_grid]]
) {
    if (f >= n_files) return;
    if (dep[file_tok[f]] != dep[file_tok[f + 1]]) atomic_fetch_min_explicit(&file_err[f], file_tok[f] | 0x80000000u, memory_order_relaxed);
}

struct TreeParams { uint n; uint levels; uint off[8]; uint len[8]; };

// dep[i] becomes the depth after token i if it is a delimiter, else INT_MAX; level-1 minima; tmatch = NONE.
kernel void syn_tree_leaf(
    device const uchar* cls    [[buffer(0)]],
    device uint*        dep    [[buffer(1)]],
    device int*         mins   [[buffer(2)]],
    device uint*        tmatch [[buffer(3)]],
    constant uint&      n      [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint c = cls[i];
    int v = INT_MAX;
    if (is_open(c)) v = int(dep[i]) + 1; else if (is_close(c)) v = int(dep[i]) - 1;
    dep[i] = uint(v);
    tmatch[i] = NONE;
    int m = simd_min(v);
    if ((i & 31u) == 0) mins[i >> 5] = m;
}

// Level l -> l + 1 minima (`in` and `out` are offset views of the same buffer).
kernel void syn_tree_up(
    device const int* in  [[buffer(0)]],
    device int*       out [[buffer(1)]],
    constant uint&    len [[buffer(2)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= len) return;
    int m = simd_min(in[j]);
    if ((j & 31u) == 0) out[j >> 5] = m;
}

inline int level_val(device const int* v0, device const int* mins, constant TreeParams& P, uint l, uint k) {
    return l == 0 ? v0[k] : mins[P.off[l] + k];
}

// For every open delimiter i with depth-after d: first j > i with value < d is its close.
kernel void syn_tree_match(
    device const int*   v0     [[buffer(0)]],
    device const int*   mins   [[buffer(1)]],
    device const uchar* cls    [[buffer(2)]],
    device uint*        tmatch [[buffer(3)]],
    constant TreeParams& P     [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.n || !is_open(cls[i])) return;
    int d = v0[i];
    uint n = P.n;
    uint found = NONE;
    uint bend = min((i | 31u) + 1u, n);
    for (uint j = i + 1; j < bend; j++) { if (v0[j] < d) { found = j; break; } }
    if (found == NONE) {
        uint idx = i >> 5;
        for (uint l = 1; l < P.levels && found == NONE; l++) {
            uint k = idx + 1;
            uint gend = min((idx | 31u) + 1u, P.len[l]);
            for (; k < gend; k++) {
                if (mins[P.off[l] + k] < d) {
                    uint kk = k;
                    for (uint lv = l; lv > 0; lv--) {
                        uint base = kk << 5;
                        uint lim = (lv - 1 == 0) ? n : P.len[lv - 1];
                        for (uint c = 0; c < 32 && base + c < lim; c++) {
                            if (level_val(v0, mins, P, lv - 1, base + c) < d) { kk = base + c; break; }
                        }
                    }
                    found = kk;
                    break;
                }
            }
            idx >>= 5;
        }
    }
    if (found != NONE) { tmatch[i] = found; tmatch[found] = i; }
}

// Every delimiter must be matched, and an open must be matched by the close of its own kind.
kernel void syn_tree_check(
    device const uchar*  cls      [[buffer(0)]],
    device const uint*   tmatch   [[buffer(1)]],
    device const uint*   file_tok [[buffer(2)]],
    device atomic_uint*  file_err [[buffer(3)]],
    constant uint&       n        [[buffer(4)]],
    constant uint&       n_files  [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint c = cls[i];
    bool bad = false;
    if (is_open(c)) { uint m = tmatch[i]; bad = (m == NONE) || (uint(cls[m]) != c + 1u); }
    else if (is_close(c)) bad = tmatch[i] == NONE;
    if (!bad) return;
    uint a = 0, b = n_files;   // last f with file_tok[f] <= i
    while (b - a > 1) { uint mid = (a + b) >> 1; if (file_tok[mid] <= i) a = mid; else b = mid; }
    atomic_fetch_min_explicit(&file_err[a], i, memory_order_relaxed);
}
