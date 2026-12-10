// Shared by the check_* libraries (after the generated header): the tables of a wave, bounded accessors and the
// item record writer. Mirrors gpu/tys.rs, gpu/flat.rs and gpu/out.rs. Every out-of-range index sets `bad` (the item
// then goes to the CPU path, a drain is redone on the CPU) instead of reading past a buffer.

struct Node {
    uint kind, flags, payload, size, parent, res, rest, lit, litval, lit_ty;
};

struct Def {
    uint kind, parent, name, ty_of;
};

// One chunk of the wave: where its slices start in the shared buffers, and its type delta (types its solver made).
struct Chunk {
    uint node_off, n_nodes, var_off, n_vars, body_off, n_bodies, ent_off, n_delta, pool_off, pool_dlen, phase;
    uint stack_off, stack_cap, n_eqs, def_off, def_cap, occ_off, occ_cap;
};

struct Glob {
    uint n_items, n_chunks, n_base, pool_blen, n_defs, n_fs, n_fld, option, result, boxed;
};

struct Cx {
    device const uint4* eb;
    device const uint4* ed;
    device const uint* pb;
    device const uint* pd;
    device const uint* ivar;
    uint n_base, pool_blen, n_delta, pool_dlen, n_vars;
    bool bad;
    uint iters;
};

inline uint4 ent(thread Cx& c, uint t) {
    if (t == UNSET || t == 0u || (t & CONST_TAG) != 0u) return uint4(0u);
    if (t < c.n_base) return c.eb[t];
    uint d = t - c.n_base;
    if (d < c.n_delta) return c.ed[d];
    c.bad = true;
    return uint4(0u);
}

inline uint kind_of(thread Cx& c, uint t) { return ent(c, t).x; }

inline uint pool_at(thread Cx& c, uint i) {
    if (i < c.pool_blen) return c.pb[i];
    uint d = i - c.pool_blen;
    if (d < c.pool_dlen) return c.pd[d];
    c.bad = true;
    return 0u;
}

inline uint list_len(thread Cx& c, uint id) {
    if (id == 0u) {
        c.bad = true;
        return 0u;
    }
    return pool_at(c, id - 1u);
}

inline uint elem(thread Cx& c, uint id, uint i) { return pool_at(c, id + i); }

inline uint ivar_at(thread Cx& c, uint v) {
    if (v < c.n_vars) return c.ivar[v];
    c.bad = true;
    return UNSET;
}

// ---- the item record (gpu/out.rs) --------------------------------------------------------------------------------

inline uint o_verdict(device uint* o) { return o[0] & ST_VERDICT; }

inline void o_set(device uint* o, uint v) {
    if ((o[0] & ST_VERDICT) != V_CPU) o[0] = (o[0] & ~ST_VERDICT) | v;
}

inline void o_cpu(device uint* o) { o_set(o, V_CPU); }
inline void o_done(device uint* o) { o_set(o, V_DONE); }
inline void o_wait(device uint* o) { o_set(o, V_WAIT); }

inline void o_eq(device uint* o, uint a, uint b) {
    uint n = (o[0] >> ST_EQ_SHIFT) & 15u;
    if (n == K_EQ) {
        o_cpu(o);
        return;
    }
    o[3u + 2u * n] = a;
    o[4u + 2u * n] = b;
    o[0] += 1u << ST_EQ_SHIFT;
}

inline void o_bm(device uint* o, uint node, uint mode) {
    uint n = (o[0] >> ST_BM_SHIFT) & 15u;
    if (n == K_BM) {
        o_cpu(o);
        return;
    }
    o[3u + 2u * K_EQ + 2u * n] = node;
    o[4u + 2u * K_EQ + 2u * n] = mode;
    o[0] += 1u << ST_BM_SHIFT;
}

inline void o_adj(device uint* o, uint node, uint code) {
    uint n = (o[0] >> ST_ADJ_SHIFT) & 15u;
    if (n == K_ADJ || (n > 0u && o[1] != node)) {
        o_cpu(o);
        return;
    }
    o[1] = node;
    o[2] |= code << (4u * n);
    o[0] += 1u << ST_ADJ_SHIFT;
}

inline void o_flag(device uint* o, uint f) { o[0] |= f; }

inline void o_padj(device uint* o, uint peeled) {
    if (peeled > 255u) {
        o_cpu(o);
        return;
    }
    o[0] = (o[0] & ~(255u << ST_PADJ_SHIFT)) | (peeled << ST_PADJ_SHIFT);
}

inline void o_mismatch(device uint* o) { o[0] += 1u << ST_MISMATCH_SHIFT; }
