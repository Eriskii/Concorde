// Semantic attributes: one bit per known attribute name on the item an outer `ATTR` node belongs to, plus the string
// literal token of `#[lang = "..."]`. `wk[b]` is the symbol id of attribute name `b` (NONE if it never occurs).

#define N_ATTR 32u

kernel void ty_attrs(
    device const uint* head   [[buffer(0)]],
    device const uint* parent [[buffer(1)]],
    device const uint* payload [[buffer(2)]],
    device const uint* tok_lo [[buffer(3)]],
    device const uint* tok_hi [[buffer(4)]],
    device const uchar* tkind [[buffer(5)]],
    device const uint* wk     [[buffer(6)]],
    device atomic_uint* abits [[buffer(7)]],
    device uint* lang_tok     [[buffer(8)]],
    constant uint& n          [[buffer(9)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n || kind_of(head[i]) != K_ATTR || (flags_of(head[i]) & 1u) != 0u) return;
    if (!ty_fuel_alive(fu_buf)) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_attrs, TY_CAP_ty_attrs);
    thread TyFuel* fu = &tf;
    uint sym = payload[i];
    uint p = parent[i];
    if (p == NONE || sym == NONE) return;
    for (uint b = 0u; b < N_ATTR; b++) {  // fuel: bounded
        if (wk[b] != sym) continue;
        atomic_fetch_or_explicit(&abits[p], 1u << b, memory_order_relaxed);
        if (b == 0u) {
            for (uint t = tok_lo[i], f = 0u; t < tok_hi[i]; t++) {
                FUEL_STEP(fu, f, ATTR_TOKS);
                if (uint(tkind[t]) == TOK_LIT_STR) { lang_tok[p] = t; break; }
            }
        }
    }
}
