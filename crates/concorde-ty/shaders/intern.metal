// The global type and list interner (see FORMAT.md, "Interner").
//
// Two open-addressing tables, one for type entries (4 words: kind, a, b, flags; the first three are the content) and
// one for lists (u32 elements in a pool, the length in the word before the first element; the list id is the pool
// offset of the first element). A table slot holds EMPTY, the id of an entry from an earlier round, or NEWBIT | q
// (claimed in this round by request q, whose content sits in the immutable request array).
//
// One round = request positions 0..n, each with a content or none:
//   insert  - probe, claim or find a slot, atomic_min the request position into the slot's `tmin`
//   flag    - request p owns its slot iff the slot is new and tmin == p (the smallest position with that content)
//   scan    - exclusive scan of the owners (type: 1 each, list: length + 1), done by concorde-gpu
//   assign  - owners write the entry at base + rank, so ids depend only on the request positions, never on timing
//   commit  - the counters advance by the scan total
//   resolve - every request reads the id of its slot
// The CAS race decides only where an entry lives, never its id. A probe sequence ends at the table size (probe overflow:
// the caller repeats with bigger tables) or, counting the retries of a failed weak CAS, at its fuel (fuel.metal; the
// stage fails).

#define EMPTY_REF 0xFFFFFFFFu
#define NEWBIT 0x80000000u
#define NO_REQ 0xFFFFFFFFu

struct IParams { uint ty_mask; uint ty_cap; uint l_mask; uint l_cap; uint pool_cap; uint pad0; uint pad1; uint pad2; };
// ctl: [0] next type id, [1] next pool word, [2] status (1 type table full, 2 list table full, 4 probe overflow)

TY_INLINE uint mix1(uint h, uint v) {
    h ^= v;
    h *= 0x9E3779B1u;
    h ^= h >> 15;
    h *= 0x85EBCA77u;
    h ^= h >> 13;
    return h;
}

TY_INLINE uint hash_ty(uint4 r) { return mix1(mix1(mix1(0x1234567u, r.x), r.y), r.z); }

kernel void ty_tab_init(
    device uint* ty_tab [[buffer(0)]],
    device uint* ty_min [[buffer(1)]],
    device uint* l_tab  [[buffer(2)]],
    device uint* l_min  [[buffer(3)]],
    constant IParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i <= p.ty_mask) { ty_tab[i] = EMPTY_REF; ty_min[i] = EMPTY_REF; }
    if (i <= p.l_mask) { l_tab[i] = EMPTY_REF; l_min[i] = EMPTY_REF; }
}

// Direct 1-dispatch seeding of the distinct preseeded primitive types (`header::preseeded()`), replacing an upload +
// full 9-dispatch `encode_types` round during `encode_init`.
kernel void ty_seed(
    constant uint4* seeds [[buffer(0)]],
    device uint* tab      [[buffer(1)]],
    device uint4* ents    [[buffer(2)]],
    device uint* ctl      [[buffer(3)]],
    constant IParams& p   [[buffer(4)]],
    constant uint& n      [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    uint base = ctl[0];
    if (base + n > p.ty_cap) { ctl[2] |= 1u; return; }
    for (uint k = 0u; k < n; k++) {  // fuel: bounded (n <= 64 preseeded primitives)
        uint4 r = seeds[k];
        uint id = base + k;
        ents[id] = r;
        uint slot = hash_ty(r) & p.ty_mask;
        for (uint pr = 0u; pr < 128u; pr++) {  // fuel: bounded (table >= 1024, n <= 64)
            if (tab[slot] == EMPTY_REF) { tab[slot] = id; break; }
            slot = (slot + 1u) & p.ty_mask;
        }
    }
    ctl[0] = base + n;
}

// ---- types -------------------------------------------------------------------------------------------------------

kernel void ty_insert(
    device const uint4* req [[buffer(0)]],
    device uint* rslot [[buffer(1)]],
    device atomic_uint* tab [[buffer(2)]],
    device atomic_uint* tmin [[buffer(3)]],
    device const uint4* ents [[buffer(4)]],
    constant IParams& p [[buffer(5)]],
    device atomic_uint* ctl [[buffer(6)]],
    constant uint& n [[buffer(7)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint4 r = req[i];
    rslot[i] = EMPTY_REF;
    if (r.x == 0u) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_insert, TY_CAP_ty_insert);
    thread TyFuel* fu = &tf;
    uint s = hash_ty(r) & p.ty_mask;
    for (uint probe = 0u, f = 0u; probe <= p.ty_mask; probe++) {
        FUEL_STEP(fu, f, TY_PROBE);
        uint cur = atomic_load_explicit(&tab[s], memory_order_relaxed);
        if (cur == EMPTY_REF) {
            uint expected = EMPTY_REF;
            if (atomic_compare_exchange_weak_explicit(
                    &tab[s], &expected, NEWBIT | i, memory_order_relaxed, memory_order_relaxed)) {
                cur = NEWBIT | i;
            } else if (expected == EMPTY_REF) {
                probe--;
                continue;
            } else {
                cur = expected;
            }
        }
        uint4 c = ((cur & NEWBIT) != 0u) ? req[cur & ~NEWBIT] : ents[cur];
        if (c.x == r.x && c.y == r.y && c.z == r.z) {
            rslot[i] = s;
            atomic_fetch_min_explicit(&tmin[s], i, memory_order_relaxed);
            return;
        }
        s = (s + 1u) & p.ty_mask;
    }
    atomic_fetch_or_explicit(&ctl[2], 4u, memory_order_relaxed);
}

kernel void ty_flag(
    device const uint* rslot [[buffer(0)]],
    device const uint* tab [[buffer(1)]],
    device const uint* tmin [[buffer(2)]],
    device uint* flags [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint s = rslot[i];
    flags[i] = (s != EMPTY_REF && (tab[s] & NEWBIT) != 0u && tmin[s] == i) ? 1u : 0u;
}

kernel void ty_assign(
    device const uint4* req [[buffer(0)]],
    device const uint* rslot [[buffer(1)]],
    device const uint* flags [[buffer(2)]],
    device const uint* offs [[buffer(3)]],
    device uint* tab [[buffer(4)]],
    device uint4* ents [[buffer(5)]],
    device const uint* ctl [[buffer(6)]],
    constant IParams& p [[buffer(7)]],
    constant uint& n [[buffer(8)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n || flags[i] == 0u) return;
    uint id = ctl[0] + offs[i];
    if (id >= p.ty_cap) return;
    ents[id] = req[i];
    tab[rslot[i]] = id;
}

kernel void ty_commit(
    device uint* ctl [[buffer(0)]],
    device const uint* total [[buffer(1)]],
    constant IParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    uint next = ctl[0] + total[0];
    if (next > p.ty_cap) { ctl[2] |= 1u; next = p.ty_cap; }
    ctl[0] = next;
}

kernel void ty_resolve(
    device const uint* rslot [[buffer(0)]],
    device const uint* tab [[buffer(1)]],
    device uint* res [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint s = rslot[i];
    res[i] = (s == EMPTY_REF) ? 0u : tab[s];
}

// ---- lists -------------------------------------------------------------------------------------------------------
// A request is (offset into `lsc`, length); length NO_REQ means no request, 0 the empty list (no table access).

TY_INLINE uint hash_list(device const uint* e, uint n, thread TyFuel* fu) {
    uint h = mix1(0x7654321u, n);
    for (uint k = 0u, f = 0u; k < n; k++) {
        FUEL_STEP(fu, f, LIST_HASH);
        h = mix1(h, e[k]);
    }
    return h;
}

kernel void ls_insert(
    device const uint* lsc [[buffer(0)]],
    device const uint2* lreq [[buffer(1)]],
    device uint* rslot [[buffer(2)]],
    device atomic_uint* tab [[buffer(3)]],
    device atomic_uint* tmin [[buffer(4)]],
    device const uint* pool [[buffer(5)]],
    constant IParams& p [[buffer(6)]],
    device atomic_uint* ctl [[buffer(7)]],
    constant uint& n [[buffer(8)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint2 r = lreq[i];
    rslot[i] = EMPTY_REF;
    if (r.y == NO_REQ || r.y == 0u) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ls_insert, TY_CAP_ls_insert);
    thread TyFuel* fu = &tf;
    device const uint* mine = lsc + r.x;
    uint s = hash_list(mine, r.y, fu) & p.l_mask;
    for (uint probe = 0u, f = 0u; probe <= p.l_mask; probe++) {
        FUEL_STEP(fu, f, LS_PROBE);
        uint cur = atomic_load_explicit(&tab[s], memory_order_relaxed);
        if (cur == EMPTY_REF) {
            uint expected = EMPTY_REF;
            if (atomic_compare_exchange_weak_explicit(
                    &tab[s], &expected, NEWBIT | i, memory_order_relaxed, memory_order_relaxed)) {
                cur = NEWBIT | i;
            } else if (expected == EMPTY_REF) {
                probe--;
                continue;
            } else {
                cur = expected;
            }
        }
        device const uint* other;
        uint m;
        if ((cur & NEWBIT) != 0u) {
            uint2 q = lreq[cur & ~NEWBIT];
            other = lsc + q.x;
            m = q.y;
        } else {
            other = pool + cur;
            m = pool[cur - 1u];
        }
        bool same = (m == r.y);
        for (uint k = 0u, fk = 0u; same && k < m; k++) {
            FUEL_STEP(fu, fk, LIST_CMP);
            same = (other[k] == mine[k]);
        }
        if (same) {
            rslot[i] = s;
            atomic_fetch_min_explicit(&tmin[s], i, memory_order_relaxed);
            return;
        }
        s = (s + 1u) & p.l_mask;
    }
    atomic_fetch_or_explicit(&ctl[2], 4u, memory_order_relaxed);
}

// size[i] = words the list takes in the pool (header + elements) if request i owns a new slot, else 0.
kernel void ls_flag(
    device const uint2* lreq [[buffer(0)]],
    device const uint* rslot [[buffer(1)]],
    device const uint* tab [[buffer(2)]],
    device const uint* tmin [[buffer(3)]],
    device uint* size [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint s = rslot[i];
    bool own = s != EMPTY_REF && (tab[s] & NEWBIT) != 0u && tmin[s] == i;
    size[i] = own ? lreq[i].y + 1u : 0u;
}

kernel void ls_assign(
    device const uint* lsc [[buffer(0)]],
    device const uint2* lreq [[buffer(1)]],
    device const uint* rslot [[buffer(2)]],
    device const uint* size [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device uint* tab [[buffer(5)]],
    device uint* pool [[buffer(6)]],
    device const uint* ctl [[buffer(7)]],
    constant IParams& p [[buffer(8)]],
    constant uint& n [[buffer(9)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n || size[i] == 0u) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ls_assign, TY_CAP_ls_assign);
    thread TyFuel* fu = &tf;
    uint at = ctl[1] + offs[i];
    uint len = size[i] - 1u;
    if (at + len + 1u > p.pool_cap) return;
    pool[at] = len;
    device const uint* src = lsc + lreq[i].x;
    for (uint k = 0u, f = 0u; k < len; k++) {
        FUEL_STEP(fu, f, LIST_COPY);
        pool[at + 1u + k] = src[k];
    }
    tab[rslot[i]] = at + 1u;
}

kernel void ls_commit(
    device uint* ctl [[buffer(0)]],
    device const uint* total [[buffer(1)]],
    constant IParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    uint next = ctl[1] + total[0];
    if (next > p.pool_cap) { ctl[2] |= 2u; next = p.pool_cap; }
    ctl[1] = next;
}

kernel void ls_resolve(
    device const uint2* lreq [[buffer(0)]],
    device const uint* rslot [[buffer(1)]],
    device const uint* tab [[buffer(2)]],
    device uint* res [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint len = lreq[i].y;
    uint s = rslot[i];
    res[i] = (len == NO_REQ) ? 0u : (len == 0u) ? EMPTY_LIST : (s == EMPTY_REF) ? 0u : tab[s];
}
