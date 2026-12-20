// Symbol interning: an open-addressing hash table keyed by text (full byte comparison on every hit). Ids are the
// pre-seeded ones, then the rank of the first occurrence in token order, so they do not depend on thread timing.

constant uint EMPTY = 0xFFFFFFFFu;
constant uint NONE_NAME = 0xFFFFFFFFu;
constant uint PRE = 0x80000000u;  // table refs with this bit are pre-seeded symbols (the rest of the bits is the id)
constant uint RANGE = 128u;       // tokens per range in the ranking passes
constant uint MAX_PROBES = 4096u;
constant uint MAX_INTERN_BYTES = 16384u;
constant uint LEX_STATUS_FUEL = 4u;

struct InternCtx {
    device const uchar* src;
    device const uchar* pre_text;
    device const uint* pre_off;
    device const uchar* t_kind;
    device const uint* t_hi;
    device const uint* t_aux;
};

// Start of the interned name of token i, or NONE if it has none.
inline uint name_lo(device const uchar* t_kind, device const uint* t_aux, uint i) {
    uint k = uint(t_kind[i]);
    uint a = t_aux[i];
    if (k == TK_IDENT || k == TK_LIFETIME) return a;
    if (k >= TK_LIT_INT && k <= TK_LIT_RAW_C_STR && a != NO_SYM) return a;
    return NONE_NAME;
}

inline uint hash_bytes(device const uchar* p, uint n) {
    uint h = 2166136261u;
    for (uint i = 0u; i < n; i++) h = (h ^ uint(p[i])) * 16777619u;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    return h;
}

// Does the text of table ref `r` equal `n` bytes at `p`? Charges each comparison against `budget`; sets `budget = 0`
// if the byte budget runs out.
__attribute__((always_inline)) inline bool ref_equals(thread const InternCtx& c, uint r, device const uchar* p, uint n, thread uint& budget) {
    device const uchar* q;
    uint m;
    if ((r & PRE) != 0u) {
        uint id = r & ~PRE;
        q = c.pre_text + c.pre_off[id];
        m = c.pre_off[id + 1u] - c.pre_off[id];
    } else {
        uint lo = c.t_aux[r];
        q = c.src + lo;
        m = c.t_hi[r] - lo;
    }
    if (m != n) return false;
    if (n > budget) {
        budget = 0u;
        return false;
    }
    budget -= n;
    for (uint i = 0u; i < n; i++) {
        if (q[i] != p[i]) return false;
    }
    return true;
}

// Finds or claims the slot for the text; returns EMPTY if the table is full or the probe/byte cap is reached. A failed
// weak CAS retries the same slot and spends a probe (at most `min(mask + 1, MAX_PROBES)` probes and `MAX_INTERN_BYTES`
// compared bytes per thread; hitting either reads as a full table so the host retries with a larger table or falls back).
inline uint table_slot(
    thread const InternCtx& c, device atomic_uint* tab_ref, uint mask, device const uchar* p, uint n, uint my_ref
) {
    uint slot = hash_bytes(p, n) & mask;
    uint max_probes = min(mask + 1u, MAX_PROBES);
    uint budget = MAX_INTERN_BYTES;
    for (uint probes = 0u; probes < max_probes; probes++) {
        uint cur = atomic_load_explicit(&tab_ref[slot], memory_order_relaxed);
        if (cur == EMPTY) {
            uint expected = EMPTY;
            if (atomic_compare_exchange_weak_explicit(
                    &tab_ref[slot], &expected, my_ref, memory_order_relaxed, memory_order_relaxed)) {
                return slot | 0x80000000u;  // claimed: top bit marks "new entry" for the caller
            }
            if (expected == EMPTY) continue;
            cur = expected;
        }
        if (ref_equals(c, cur, p, n, budget)) return slot;
        if (budget == 0u) return EMPTY;
        slot = (slot + 1u) & mask;
    }
    return EMPTY;
}

kernel void lex_tab_init(
    device uint* tab_ref [[buffer(0)]],
    device uint* tab_first [[buffer(1)]],
    device uint* tab_id [[buffer(2)]],
    constant uint& cap [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < cap) {
        tab_ref[gid] = EMPTY;
        tab_first[gid] = EMPTY;
        tab_id[gid] = EMPTY;
    }
}

kernel void lex_preseed(
    device const uchar* src [[buffer(0)]],
    device const uchar* pre_text [[buffer(1)]],
    device const uint* pre_off [[buffer(2)]],
    device atomic_uint* tab_ref [[buffer(3)]],
    device uint* tab_id [[buffer(4)]],
    device uint* sym_lo [[buffer(5)]],
    device uint* sym_hi [[buffer(6)]],
    device atomic_uint* status [[buffer(7)]],
    constant uint& cap [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= SYM_FIRST_DYNAMIC) return;
    InternCtx c = {src, pre_text, pre_off, nullptr, nullptr, nullptr};
    uint n = pre_off[gid + 1u] - pre_off[gid];
    uint r = table_slot(c, tab_ref, cap - 1u, pre_text + pre_off[gid], n, PRE | gid);
    if (r == EMPTY) {
        atomic_fetch_or_explicit(&status[0], 1u, memory_order_relaxed);
    } else {
        tab_id[r & 0x7FFFFFFFu] = gid;
    }
    sym_lo[gid] = EMPTY;
    sym_hi[gid] = EMPTY;
}

kernel void lex_intern_insert(
    device const uchar* src [[buffer(0)]],
    device const uchar* pre_text [[buffer(1)]],
    device const uint* pre_off [[buffer(2)]],
    device const uchar* t_kind [[buffer(3)]],
    device const uint* t_hi [[buffer(4)]],
    device const uint* t_aux [[buffer(5)]],
    device const uint* n_tokens [[buffer(6)]],
    device atomic_uint* tab_ref [[buffer(7)]],
    device atomic_uint* tab_first [[buffer(8)]],
    device uint* tok_slot [[buffer(9)]],
    device atomic_uint* status [[buffer(10)]],
    constant uint& cap [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_tokens[0]) return;
    if ((atomic_load_explicit(&status[0], memory_order_relaxed) & LEX_STATUS_FUEL) != 0u) {
        tok_slot[gid] = EMPTY;
        return;
    }
    uint lo = name_lo(t_kind, t_aux, gid);
    if (lo == NONE_NAME) return;
    uint len = t_hi[gid] - lo;
    if (len > MAX_INTERN_BYTES) {
        atomic_fetch_or_explicit(&status[0], LEX_STATUS_FUEL, memory_order_relaxed);
        tok_slot[gid] = EMPTY;
        return;
    }
    InternCtx c = {src, pre_text, pre_off, t_kind, t_hi, t_aux};
    uint r = table_slot(c, tab_ref, cap - 1u, src + lo, len, gid);
    if (r == EMPTY) {
        atomic_fetch_or_explicit(&status[0], 1u, memory_order_relaxed);
        tok_slot[gid] = EMPTY;
        return;
    }
    if ((r & 0x80000000u) != 0u) {
        uint claimed = atomic_fetch_add_explicit(&status[2], 1u, memory_order_relaxed) + 1u;
        if (claimed > (cap >> 2) * 3u) atomic_fetch_or_explicit(&status[0], 1u, memory_order_relaxed);
    }
    uint slot = r & 0x7FFFFFFFu;
    tok_slot[gid] = slot;
    atomic_fetch_min_explicit(&tab_first[slot], gid, memory_order_relaxed);
}

// Is token i the first occurrence of a symbol that is not pre-seeded?
inline bool is_new_symbol(
    device const uchar* t_kind, device const uint* t_aux, device const uint* tok_slot,
    device const uint* tab_first, device const uint* tab_id, uint i
) {
    if (name_lo(t_kind, t_aux, i) == NONE_NAME) return false;
    uint slot = tok_slot[i];
    return slot != EMPTY && tab_first[slot] == i && tab_id[slot] == EMPTY;
}

kernel void lex_rank_count(
    device const uchar* t_kind [[buffer(0)]],
    device const uint* t_aux [[buffer(1)]],
    device const uint* tok_slot [[buffer(2)]],
    device const uint* tab_first [[buffer(3)]],
    device const uint* tab_id [[buffer(4)]],
    device const uint* n_tokens [[buffer(5)]],
    device uint* range_cnt [[buffer(6)]],
    uint r [[thread_position_in_grid]]
) {
    uint n = n_tokens[0];
    uint lo = r * RANGE;
    if (lo >= n) return;
    uint hi = min(lo + RANGE, n);
    uint cnt = 0u;
    for (uint i = lo; i < hi; i++) cnt += is_new_symbol(t_kind, t_aux, tok_slot, tab_first, tab_id, i) ? 1u : 0u;
    range_cnt[r] = cnt;
}

kernel void lex_rank_assign(
    device const uchar* t_kind [[buffer(0)]],
    device const uint* t_hi [[buffer(1)]],
    device const uint* t_aux [[buffer(2)]],
    device const uint* tok_slot [[buffer(3)]],
    device const uint* tab_first [[buffer(4)]],
    device uint* tab_id [[buffer(5)]],
    device const uint* n_tokens [[buffer(6)]],
    device const uint* range_cnt [[buffer(7)]],
    device uint* sym_lo [[buffer(8)]],
    device uint* sym_hi [[buffer(9)]],
    uint r [[thread_position_in_grid]]
) {
    uint n = n_tokens[0];
    uint lo = r * RANGE;
    if (lo >= n) return;
    uint hi = min(lo + RANGE, n);
    uint rank = range_cnt[r];
    for (uint i = lo; i < hi; i++) {
        uint nl = name_lo(t_kind, t_aux, i);
        if (nl == NONE_NAME) continue;
        uint slot = tok_slot[i];
        if (slot == EMPTY || tab_first[slot] != i) continue;
        uint id = tab_id[slot];
        if (id == EMPTY) {
            id = SYM_FIRST_DYNAMIC + rank++;
            tab_id[slot] = id;
        }
        sym_lo[id] = nl;
        sym_hi[id] = t_hi[i];
    }
}

kernel void lex_intern_final(
    device const uchar* t_kind [[buffer(0)]],
    device uint* t_aux [[buffer(1)]],
    device const uint* tok_slot [[buffer(2)]],
    device const uint* tab_id [[buffer(3)]],
    device const uint* n_tokens [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_tokens[0]) return;
    if (name_lo(t_kind, t_aux, gid) == NONE_NAME) return;
    uint slot = tok_slot[gid];
    t_aux[gid] = slot == EMPTY ? NO_SYM : tab_id[slot];
}
