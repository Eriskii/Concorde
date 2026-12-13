// Binding tables of a match: a line-by-line mirror of src/bindings.rs.

struct PCx {
    device const uint4* code;
    device const uint4* arms;
    device const uint* meta;
    uint arm;
    uint meta_off;
    uint nb;
    uint nr;
    // tables
    device uint* nit;     // MAX_REPS
    device uint* cbase;   // MAX_REPS
    device uint* bbase;   // MAX_BINDINGS
    device uint* cfirst;  // tab_cap
    device uint* ccount;  // tab_cap
    device uint2* bval;   // tab_cap
};

inline uint bi_frag(thread const PCx& c, uint x) { return c.meta[c.meta_off + 4 * x] & 255u; }
inline uint bi_depth(thread const PCx& c, uint x) { return (c.meta[c.meta_off + 4 * x] >> 8) & 255u; }
inline uint bi_chain(thread const PCx& c, uint x, uint k) {
    uint w = c.meta[c.meta_off + 4 * x + 1 + (k >> 2)];
    return (w >> (8 * (k & 3u))) & 255u;
}
inline uint rep_parent(thread const PCx& c, uint r) { return c.meta[c.meta_off + 4 * c.nb + r]; }

// Builds the tables from the log chain ending at `head`; returns 0, PS_OVER_TABLES, or PS_FUEL when the chain is longer
// than the log (GPU safety rule 0: an acyclic chain has at most `log_cap` entries).
inline uint build_tables(
    thread PCx& c, device const uint4* log, uint head, device uint* order, uint tab_cap, uint log_cap
) {
    uint n = 0;
    uint l = head;
    while (l != LOG_NIL) {
        if (n >= log_cap) return PS_FUEL;
        order[n++] = l;
        l = log[l].x;
    }
    for (uint r = 0; r < MAX_REPS; r++) c.nit[r] = 0;
    for (uint q = n; q > 0; q--) {
        uint w = log[order[q - 1]].y;
        if ((w >> 24) == EV_ITER) c.nit[w & 0xFFFFFFu]++;
    }
    uint c_total = 0, b_total = 0;
    for (uint r = 0; r < c.nr; r++) {
        c.cbase[r] = c_total;
        uint p = rep_parent(c, r);
        c_total += (p == 0xFFu) ? 1u : c.nit[p];
    }
    for (uint x = 0; x < c.nb; x++) {
        c.bbase[x] = b_total;
        uint d = bi_depth(c, x);
        b_total += (d == 0) ? 1u : c.nit[bi_chain(c, x, d - 1)];
    }
    if (c_total > tab_cap || b_total > tab_cap) return PS_OVER_TABLES;
    for (uint i = 0; i < c_total; i++) {
        c.cfirst[i] = 0;
        c.ccount[i] = 0;
    }
    for (uint i = 0; i < b_total; i++) c.bval[i] = uint2(0, 0);
    uint cur[MAX_REPS], cnt[MAX_REPS];
    for (uint r = 0; r < MAX_REPS; r++) {
        cur[r] = 0;
        cnt[r] = 0;
    }
    for (uint q = n; q > 0; q--) {
        uint4 e = log[order[q - 1]];
        uint id = e.y & 0xFFFFFFu;
        if ((e.y >> 24) == EV_ITER) {
            uint p = rep_parent(c, id);
            uint pg = (p == 0xFFu) ? 0u : cur[p];
            uint g = cnt[id];
            cnt[id] += 1;
            cur[id] = g;
            uint ix = c.cbase[id] + pg;
            if (c.ccount[ix] == 0) c.cfirst[ix] = g;
            c.ccount[ix] += 1;
        } else {
            uint d = bi_depth(c, id);
            uint g = (d == 0) ? 0u : cur[bi_chain(c, id, d - 1)];
            c.bval[c.bbase[id] + g] = uint2(e.z, e.w);
        }
    }
    return 0;
}

inline uint2 t_range(thread const PCx& c, uint x, uint k, uint g) {
    uint r = bi_chain(c, x, k);
    uint ix = c.cbase[r] + (k == 0 ? 0u : g);
    return uint2(c.cfirst[ix], c.ccount[ix]);
}

// 0 ok, 1 error. `t` = number of transcriber indices.
inline uint t_lookup(thread const PCx& c, uint x, thread const uint* idx, uint t, thread uint2& out) {
    uint m = bi_depth(c, x);
    uint g = 0;
    for (uint k = 0; k < m; k++) {
        if (k >= t) return 1;
        uint2 fc = t_range(c, x, k, g);
        if (idx[k] >= fc.y) return 1;
        g = fc.x + idx[k];
    }
    out = c.bval[c.bbase[x] + g];
    return 0;
}

// Returns 0 ok (count in `out`, `has` false when not repeating), 1 error.
inline uint t_iter_count(thread const PCx& c, uint x, thread const uint* idx, uint t, thread bool& has, thread uint& out) {
    uint m = bi_depth(c, x);
    has = false;
    if (t >= m) return 0;
    uint g = 0;
    for (uint k = 0; k < t; k++) {
        uint2 fc = t_range(c, x, k, g);
        if (idx[k] >= fc.y) return 1;
        g = fc.x + idx[k];
    }
    has = true;
    out = t_range(c, x, t, g).y;
    return 0;
}

// `${count(x, depth)}`: the level `depth` above x's innermost, up to 2 levels below the current one; deeper needs the
// host (status 2).
inline uint t_count(thread const PCx& c, uint x, uint depth, thread const uint* idx, uint t, thread uint& out) {
    uint m = bi_depth(c, x);
    uint lvl = min(t, m);
    if (lvl >= m) return 1;
    uint g = 0;
    for (uint k = 0; k < lvl; k++) {
        uint2 fc = t_range(c, x, k, g);
        if (idx[k] >= fc.y) return 1;
        g = fc.x + idx[k];
    }
    if (lvl + depth >= m) return 1;
    // rustc's `count_repetitions`: depth 0 is the innermost level (as `Bindings::count`).
    depth = m - lvl - 1 - depth;
    if (depth > 2) return 2;
    uint2 r0 = t_range(c, x, lvl, g);
    if (depth == 0) {
        out = r0.y;
        return 0;
    }
    uint total = 0;
    for (uint a = r0.x; a < r0.x + r0.y; a++) {
        uint2 r1 = t_range(c, x, lvl + 1, a);
        if (depth == 1) {
            total += r1.y;
        } else {
            for (uint b = r1.x; b < r1.x + r1.y; b++) total += t_range(c, x, lvl + 2, b).y;
        }
    }
    out = total;
    return 0;
}

