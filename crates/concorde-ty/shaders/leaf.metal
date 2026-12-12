// Token-level facts of W nodes, computed once before the lowering rounds: const leaves (array lengths, const
// arguments) and the headers of fn signatures and fn pointer types. `wleaf[w] = (kind, a, b, c)`.
//
// Const leaves: kind 1 = integer (a, b = low and high 32 bits, sign-extended to 64 bits), 2 = identifier (a = symbol),
// 3 = anything else (an expression this stage does not evaluate), 4 = bool (a = 0/1). Signature headers: x = header
// word (`FNH_*`, ABI code << FNH_ABI_SHIFT), y = 1 for `async`.

struct LeafParams { uint n_syms_unused; uint pad0; uint pad1; uint pad2; };

inline uint abi_code_of(device const uchar* src, uint lo, uint hi) {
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

inline uint digit_value(uchar ch) {
    if (ch >= '0' && ch <= '9') return uint(ch - '0');
    if (ch >= 'a' && ch <= 'f') return 10u + uint(ch - 'a');
    if (ch >= 'A' && ch <= 'F') return 10u + uint(ch - 'A');
    return 99u;
}

// Value of an integer literal token (digits, `_`, base prefix, suffix), as 64 bits.
inline ulong int_literal(device const uchar* src, uint lo, uint hi, thread TyFuel* fu) {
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

inline uint4 const_leaf(
    device const uchar* tkind, device const uint* taux, device const uint* tlo_b, device const uint* thi_b,
    device const uchar* src, uint lo, uint hi, thread TyFuel* fu
) {
    // Strip one pair of braces: `{ N }`.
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
        if (!neg && k == TOK_IDENT) {
            uint s = taux[lo];
            if (s == SYM_TRUE) return uint4(4u, 1u, 0u, 0u);
            if (s == SYM_FALSE) return uint4(4u, 0u, 0u, 0u);
            return uint4(2u, s, 0u, 0u);
        }
    }
    return uint4(3u, 0u, 0u, 0u);
}

// Header word of a signature from the FN item (`fnode`) or the fn pointer type itself.
inline uint sig_header(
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
    if (w >= n || !ty_fuel_alive(fu_buf)) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_leaf_info, TY_CAP_ty_leaf_info);
    thread TyFuel* fu = &tf;
    uint4 r = wrec[w];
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
