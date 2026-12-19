// Token-level facts of W nodes, computed once before the lowering rounds: const leaves (array lengths, const
// arguments) and the headers of fn signatures and fn pointer types. `wleaf[w] = (kind, a, b, c)`.
//
// Const leaves: kind 1 = integer (a, b = low and high 32 bits, sign-extended to 64 bits), 2 = identifier (a = symbol),
// 3 = anything else (an expression this stage does not evaluate), 4 = bool (a = 0/1), 5 = 128-bit integer where
// words 1 and 2 are equal (a = w0, b = w1 = w2, c = w3: `u128::MAX`, `i128::MAX`, `-i128::MAX`, `i128::MIN`). Signature
// headers: x = header word (`FNH_*`, ABI code << FNH_ABI_SHIFT), y = 1 for `async`.

struct LeafParams { uint n_syms_unused; uint pad0; uint pad1; uint pad2; };

TY_INLINE uint abi_code_of(device const uchar* src, uint lo, uint hi) {
    // `lo..hi` is the string literal including its quotes.
    uint n = hi - lo - 2u;
    for (uint c = 0u; c < N_ABI; c++) {  // fuel: bounded
        uint a = ABI_OFF[c], b = ABI_OFF[c + 1u];
        if (b - a != n) continue;
        bool same = true;
        for (uint i = 0u; same && i < n; i++) same = (src[lo + 1u + i] == ABI_TEXT[a + i]);  // fuel: bounded (n = b - a)
        if (same) return c;
    }
    return N_ABI;  // "other"
}

TY_INLINE uint digit_value(uchar ch) {
    if (ch >= '0' && ch <= '9') return uint(ch - '0');
    if (ch >= 'a' && ch <= 'f') return 10u + uint(ch - 'a');
    if (ch >= 'A' && ch <= 'F') return 10u + uint(ch - 'A');
    return 99u;
}

// Value of an integer literal token (digits, `_`, base prefix, suffix), as 64 bits.
TY_INLINE ulong int_literal(device const uchar* src, uint lo, uint hi, thread TyFuel* fu) {
    uint i = lo;
    uint base = 10u;
    if (hi - lo > 2u && src[lo] == '0') {
        uchar b = src[lo + 1u];
        if (b == 'x') { base = 16u; i += 2u; }
        else if (b == 'b') { base = 2u; i += 2u; }
        else if (b == 'o') { base = 8u; i += 2u; }
    }
    ulong v = 0ul;
    for (uint f = 0u; i < hi; i++) {
        FUEL_STEP(fu, f, LIT_BYTES);
        uchar ch = src[i];
        if (ch == '_') continue;
        uint d = digit_value(ch);
        if (d >= base) break;  // a suffix such as `usize`
        v = v * ulong(base) + ulong(d);
    }
    return v;
}

// Value of `<int_prim>::MAX`, `<int_prim>::MIN`, or `<int_prim>::BITS` (if it fits in 64 bits, sign-extended).
TY_INLINE bool prim_int_const(uint ty_sym, device const uchar* src, uint lo, uint hi, thread ulong& out) {
    uint len = hi - lo;
    uint item = 0u;  // 1 = MAX, 2 = MIN, 3 = BITS
    if (len == 3u && src[lo] == 'M' && src[lo + 1u] == 'A' && src[lo + 2u] == 'X') item = 1u;
    else if (len == 3u && src[lo] == 'M' && src[lo + 1u] == 'I' && src[lo + 2u] == 'N') item = 2u;
    else if (len == 4u && src[lo] == 'B' && src[lo + 1u] == 'I' && src[lo + 2u] == 'T' && src[lo + 3u] == 'S') item = 3u;
    else return false;
    uint bits = 0u;
    bool sig = false;
    switch (ty_sym) {
        case SYM_I8: bits = 8u; sig = true; break;
        case SYM_I16: bits = 16u; sig = true; break;
        case SYM_I32: bits = 32u; sig = true; break;
        case SYM_I64: case SYM_ISIZE: bits = 64u; sig = true; break;
        case SYM_I128: bits = 128u; sig = true; break;
        case SYM_U8: bits = 8u; break;
        case SYM_U16: bits = 16u; break;
        case SYM_U32: bits = 32u; break;
        case SYM_U64: case SYM_USIZE: bits = 64u; break;
        case SYM_U128: bits = 128u; break;
        default: return false;
    }
    if (item == 3u) { out = ulong(bits); return true; }
    if (item == 2u) {
        if (!sig) { out = 0ul; return true; }
        if (bits > 64u) return false;
        out = ulong(0) - (ulong(1) << (bits - 1u));
        return true;
    }
    if (bits > 64u) return false;
    if (sig) {
        out = (ulong(1) << (bits - 1u)) - ulong(1);
    } else {
        out = (bits == 64u) ? ~ulong(0) : ((ulong(1) << bits) - ulong(1));
    }
    return true;
}

// 128-bit `<u128|i128>::{MAX, MIN}` values that do not fit in 64 bits; in all four cases words 1 and 2 match.
TY_INLINE bool prim_int_const_128(
    uint ty_sym, device const uchar* src, uint lo, uint hi, bool neg, thread uint4& out
) {
    if (ty_sym != SYM_U128 && ty_sym != SYM_I128) return false;
    uint len = hi - lo;
    bool is_max = len == 3u && src[lo] == 'M' && src[lo + 1u] == 'A' && src[lo + 2u] == 'X';
    bool is_min = len == 3u && src[lo] == 'M' && src[lo + 1u] == 'I' && src[lo + 2u] == 'N';
    if (ty_sym == SYM_U128 && is_max && !neg) {
        out = uint4(5u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        return true;
    }
    if (ty_sym == SYM_I128 && is_max) {
        out = neg ? uint4(5u, 1u, 0u, 0x80000000u) : uint4(5u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFFu);
        return true;
    }
    if (ty_sym == SYM_I128 && is_min && !neg) {
        out = uint4(5u, 0u, 0u, 0x80000000u);
        return true;
    }
    return false;
}

TY_INLINE uint4 const_leaf(
    device const uchar* tkind, device const uint* taux, device const uint* tlo_b, device const uint* thi_b,
    device const uchar* src, uint lo, uint hi, thread TyFuel* fu
) {
    // Strip one pair of braces: `{ N }`, `{ usize::MAX }`.
    if (hi - lo >= 2u && tkind[lo] == 17u && tkind[hi - 1u] == 18u) { lo++; hi--; }
    bool neg = false;
    if (hi > lo && tkind[lo] == TOK_PUNCT && taux[lo] == '-') { neg = true; lo++; }
    if (hi - lo == 1u) {
        uint k = uint(tkind[lo]);
        if (k == TOK_LIT_INT) {
            ulong v = int_literal(src, tlo_b[lo], thi_b[lo], fu);
            if (neg) v = ulong(0) - v;
            return uint4(1u, uint(v), uint(v >> 32), 0u);
        }
        if (!neg && k == TOK_LIT_CHAR) {
            uint a = tlo_b[lo], b = thi_b[lo];
            if (b - a == 3u && src[a] == '\'' && src[a + 2u] == '\'' && src[a + 1u] != '\\' && src[a + 1u] < 0x80u) {
                return uint4(1u, uint(src[a + 1u]), 0u, 0u);
            }
            if (b - a == 4u && src[a] == '\'' && src[a + 1u] == '\\' && src[a + 3u] == '\'') {
                uchar e = src[a + 2u];
                uint ch = NONE;
                if (e == '0') ch = 0u;
                else if (e == 'n') ch = 10u;
                else if (e == 'r') ch = 13u;
                else if (e == 't') ch = 9u;
                else if (e == '\\') ch = 92u;
                else if (e == '\'') ch = 39u;
                else if (e == '"') ch = 34u;
                if (ch != NONE) return uint4(1u, ch, 0u, 0u);
            }
        }
        if (!neg && k == TOK_IDENT) {
            uint s = taux[lo];
            if (s == SYM_TRUE) return uint4(4u, 1u, 0u, 0u);
            if (s == SYM_FALSE) return uint4(4u, 0u, 0u, 0u);
            return uint4(2u, s, 0u, 0u);
        }
    }
    // `<int_prim>::MAX`, `<int_prim>::MIN`, `<int_prim>::BITS` (also `<<int_prim>>::...`).
    uint ty_tok = NONE, item_tok = NONE;
    if (hi - lo == 4u && tkind[lo] == TOK_IDENT && tkind[lo + 1u] == TOK_PUNCT && taux[lo + 1u] == ':' &&
        tkind[lo + 2u] == TOK_PUNCT && taux[lo + 2u] == ':' && tkind[lo + 3u] == TOK_IDENT) {
        ty_tok = lo;
        item_tok = lo + 3u;
    } else if (hi - lo == 6u && tkind[lo] == TOK_PUNCT && taux[lo] == '<' && tkind[lo + 1u] == TOK_IDENT &&
               tkind[lo + 2u] == TOK_PUNCT && taux[lo + 2u] == '>' && tkind[lo + 3u] == TOK_PUNCT &&
               taux[lo + 3u] == ':' && tkind[lo + 4u] == TOK_PUNCT && taux[lo + 4u] == ':' &&
               tkind[lo + 5u] == TOK_IDENT) {
        ty_tok = lo + 1u;
        item_tok = lo + 5u;
    }
    if (ty_tok != NONE) {
        ulong v = 0ul;
        if (prim_int_const(taux[ty_tok], src, tlo_b[item_tok], thi_b[item_tok], v)) {
            if (neg) v = ulong(0) - v;
            return uint4(1u, uint(v), uint(v >> 32), 0u);
        }
        uint4 out128 = uint4(0u);
        if (prim_int_const_128(taux[ty_tok], src, tlo_b[item_tok], thi_b[item_tok], neg, out128)) {
            return out128;
        }
    }
    return uint4(3u, 0u, 0u, 0u);
}

// Header word of a signature from the FN item (`fnode`) or the fn pointer type itself.
TY_INLINE uint sig_header(
    device const uint* head, device const uint* parent, device const uint* size, device const uint* payload,
    device const uint* tlo_b, device const uint* thi_b, device const uchar* src, uint holder, bool is_item,
    thread TyFuel* fu
) {
    uint fl = flags_of(head[holder]);
    uint hdr = 0u;
    uint abi = 0u;
    bool unsafe_ = (fl & A_F_UNSAFE) != 0u;
    uint abi_node = NONE;
    if ((fl & A_F_EXTERN) != 0u) {
        abi_node = find_child(head, size, holder, K_ABI, fu);
        abi = 1u;  // bare `extern` is "C"
    }
    if (is_item) {
        uint il = parent[holder];
        uint eb = (il == NONE) ? NONE : parent[il];
        if (eb != NONE && kind_of(head[eb]) == K_EXTERN_BLOCK) {
            // Foreign fns are unsafe unless `safe`, and use the block's ABI ("C" by default).
            unsafe_ = (fl & A_F_SAFE) == 0u;
            abi = 1u;
            abi_node = find_child(head, size, eb, K_ABI, fu);
        }
    }
    if (abi_node != NONE && payload[abi_node] != NONE) {
        uint t = payload[abi_node];
        abi = abi_code_of(src, tlo_b[t], thi_b[t]);
    }
    if (unsafe_) hdr |= FNH_UNSAFE;
    return hdr | (abi << FNH_ABI_SHIFT);
}

kernel void ty_leaf_info(
    device const uint4* wrec [[buffer(0)]],
    device const uint* head  [[buffer(1)]],
    device const uint* parent [[buffer(2)]],
    device const uint* size  [[buffer(3)]],
    device const uint* payload [[buffer(4)]],
    device const uint* tok_lo [[buffer(5)]],
    device const uint* tok_hi [[buffer(6)]],
    device const uchar* tkind [[buffer(7)]],
    device const uint* taux  [[buffer(8)]],
    device const uint* tlo_b [[buffer(9)]],
    device const uint* thi_b [[buffer(10)]],
    device const uchar* src  [[buffer(11)]],
    device uint4* wleaf      [[buffer(12)]],
    constant uint& n         [[buffer(13)]],
    device const uint* abits [[buffer(14)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint w [[thread_position_in_grid]]
) {
    if (w >= n) return;
    uint4 r = wrec[w];
    if (r.w != OP_ARRAY_LEN && r.w != OP_CONST_ARG && r.w != OP_FN_PTR && r.w != OP_SIG) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_leaf_info, TY_CAP_ty_leaf_info);
    thread TyFuel* fu = &tf;
    uint node = r.x;
    uint4 leaf = uint4(0u, 0u, 0u, 0u);
    if (r.w == OP_ARRAY_LEN || r.w == OP_CONST_ARG) {
        leaf = const_leaf(tkind, taux, tlo_b, thi_b, src, tok_lo[node], tok_hi[node], fu);
    } else if (r.w == OP_FN_PTR) {
        leaf.x = sig_header(head, parent, size, payload, tlo_b, thi_b, src, node, false, fu);
        if ((flags_of(head[node]) & A_F_VARIADIC) != 0u) leaf.x |= FNH_VARIADIC;
    } else if (r.w == OP_SIG) {
        uint f = parent[node];
        leaf.x = sig_header(head, parent, size, payload, tlo_b, thi_b, src, f, true, fu);
        // A safe `#[target_feature]` fn has an unsafe signature (it is callable safely only where the feature is on).
        if ((abits[f] & (1u << ATTR_TARGET_FEATURE)) != 0u) leaf.x |= FNH_UNSAFE;
        leaf.y = (flags_of(head[f]) & A_F_ASYNC) != 0u ? 1u : 0u;
        uint c = node + 1u, end = node + size[node], fc = 0u;
        while (c < end) {
            FUEL_STEP(fu, fc, SIG_VARIADIC);
            if (kind_of(head[c]) == K_PARAM && (flags_of(head[c]) & A_F_VARIADIC) != 0u) leaf.x |= FNH_VARIADIC;
            c += size[c];
        }
    }
    wleaf[w] = leaf;
}
