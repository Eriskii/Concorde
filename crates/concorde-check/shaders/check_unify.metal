// `Infer::drain` on the GPU (mirrors gpu/unify.rs): one thread per chunk pops the chunk's equality stack in the CPU's
// order and binds variables in place. Bounded: FUEL_GDRAIN steps, stack / occurs / deferred buffers of fixed
// capacity, FUEL_UCHAIN per variable chain, OCCURS_POPS per occurs check. Any limit or out-of-range read sets a
// status bit and stops the thread; the host then drains that chunk again on the CPU from the state before.

#define S_FUEL 1u
#define S_STACK 2u
#define S_DEFER 4u
#define S_OCCURS 8u
#define S_BAD 16u
#define S_CHAIN 32u

struct Dx {
    Cx c;
    device uint* iv;
    device uint* st;
    uint n, cap;
    device uint* occ;
    uint occ_cap;
    device uint* def;
    uint ndef, def_cap;
    uint status, max_chain;
};

inline uint dyn_nargs(thread Cx& c, uint l) { return elem(c, l, 2u + elem(c, l, 1u)); }

inline uint nkids(thread Cx& c, uint t) {
    uint4 e = ent(c, t);
    switch (e.x) {
        case TK_TUPLE: return list_len(c, e.y);
        case TK_ARRAY: return 2u;
        case TK_SLICE:
        case TK_PTR_CONST:
        case TK_PTR_MUT:
        case TK_REF:
        case TK_REF_MUT: return 1u;
        case TK_FN_DEF:
        case TK_CLOSURE:
        case TK_ADT:
        case TK_ALIAS_PROJ:
        case TK_ALIAS_OPAQUE:
        case TK_ALIAS_INHERENT:
        case TK_ALIAS_FREE: return (e.z != 0u && e.z != UNSET) ? list_len(c, e.z) : 0u;
        case TK_FN_PTR: {
            uint n = list_len(c, e.y);
            return n > 0u ? n - 1u : 0u;
        }
        case TK_DYN: {
            uint p = 2u + elem(c, e.y, 1u);
            uint nargs = elem(c, e.y, p);
            return nargs + elem(c, e.y, p + 1u + nargs);
        }
        default: return 0u;
    }
}

inline uint kid(thread Cx& c, uint t, uint j) {
    uint4 e = ent(c, t);
    switch (e.x) {
        case TK_TUPLE: return elem(c, e.y, j);
        case TK_ARRAY: return j == 0u ? e.y : (CONST_TAG | e.z);
        case TK_SLICE:
        case TK_PTR_CONST:
        case TK_PTR_MUT:
        case TK_REF:
        case TK_REF_MUT: return e.y;
        case TK_FN_PTR: return elem(c, e.y, 1u + j);
        case TK_DYN: {
            uint p = 2u + elem(c, e.y, 1u);
            uint nargs = elem(c, e.y, p);
            if (j < nargs) return elem(c, e.y, p + 1u + j);
            return elem(c, e.y, p + 1u + nargs + 1u + 2u * (j - nargs) + 1u);
        }
        default: return elem(c, e.z, j);
    }
}

inline uint ushallow(thread Dx& d, uint t) {
    uint n = 0u;
    for (uint i = 0u; i < FUEL_UCHAIN; i++) {
        uint4 e = ent(d.c, t);
        if (e.x != TK_INFER) {
            d.max_chain = max(d.max_chain, n);
            return t;
        }
        uint b = ivar_at(d.c, e.y);
        if (b == UNSET) {
            d.max_chain = max(d.max_chain, n);
            return t;
        }
        t = b;
        n++;
    }
    d.status |= S_CHAIN;
    return t;
}

inline bool class_ok(thread Cx& c, uint cls, uint t) {
    uint k = kind_of(c, t);
    if (cls == 1u) return k == TK_INT || k == TK_UINT || k == TK_INFER || k == TK_ERROR;
    if (cls == 2u) return k == TK_FLOAT || k == TK_INFER || k == TK_ERROR;
    return true;
}

inline bool occurs(thread Dx& d, uint v, uint t) {
    if ((ent(d.c, t).w & TF_HAS_INFER) == 0u) return false;
    uint on = 0u;
    d.occ[on++] = t;
    for (uint n = 1u; on > 0u; n++) {
        uint x = d.occ[--on];
        if (n > OCCURS_POPS) return true;
        if (x == UNSET || x == 0u || (x & CONST_TAG) != 0u || (ent(d.c, x).w & TF_HAS_INFER) == 0u) continue;
        uint4 e = ent(d.c, x);
        if (e.x == TK_INFER) {
            if (e.y == v) return true;
            uint b = ivar_at(d.c, e.y);
            if (b != UNSET) {
                if (on == d.occ_cap) {
                    d.status |= S_OCCURS;
                    return false;
                }
                d.occ[on++] = b;
            }
            continue;
        }
        uint nk = nkids(d.c, x);
        for (uint j = 0u; j < nk; j++) {
            if (on == d.occ_cap) {
                d.status |= S_OCCURS;
                return false;
            }
            d.occ[on++] = kid(d.c, x, j);
        }
    }
    return false;
}

inline void bind(thread Dx& d, uint v, uint t) {
    if (v < d.c.n_vars) d.iv[v] = t;
    else d.status |= S_BAD;
}

bool ustep(thread Dx& d, uint p, uint t) {
    if (p == t) return true;
    if (p == UNSET || t == UNSET || p == 0u || t == 0u) return false;
    if (((p ^ t) & CONST_TAG) != 0u) {
        uint cc = ((p & CONST_TAG) != 0u ? p : t) & ~CONST_TAG;
        uint other = (p & CONST_TAG) != 0u ? t : p;
        return list_len(d.c, cc) == 0u || elem(d.c, cc, 0u) == CK_ERROR || kind_of(d.c, other) == TK_ERROR;
    }
    if ((p & CONST_TAG) != 0u) {
        uint pc = p & ~CONST_TAG, tc = t & ~CONST_TAG;
        if (list_len(d.c, pc) == 0u || list_len(d.c, tc) == 0u) return true;
        uint p0 = elem(d.c, pc, 0u), t0 = elem(d.c, tc, 0u);
        return p0 == CK_ERROR || t0 == CK_ERROR || p0 == CK_UNEVAL || t0 == CK_UNEVAL ||
               (p0 == CK_PARAM && t0 == CK_PARAM && elem(d.c, pc, 1u) == elem(d.c, tc, 1u));
    }
    p = ushallow(d, p);
    t = ushallow(d, t);
    if (p == t) return true;
    uint4 pe = ent(d.c, p), te = ent(d.c, t);
    bool pi = pe.x == TK_INFER, ti = te.x == TK_INFER;
    if (pi && ti) {
        uint cp = pe.z, ct = te.z;
        if (cp != 0u && ct != 0u && cp != ct) return false;
        if (cp != ct) {
            if (cp < ct) bind(d, pe.y, t);
            else bind(d, te.y, p);
        } else if (pe.y > te.y) {
            bind(d, pe.y, t);
        } else {
            bind(d, te.y, p);
        }
        return true;
    }
    if (pi || ti) {
        uint4 v = pi ? pe : te;
        uint other = pi ? t : p;
        if (!class_ok(d.c, v.z, other) || occurs(d, v.y, other)) return false;
        bind(d, v.y, other);
        return true;
    }
    if (pe.x == TK_ALIAS_PROJ || te.x == TK_ALIAS_PROJ) {
        if (d.ndef == d.def_cap) {
            d.status |= S_DEFER;
            return true;
        }
        d.def[2u * d.ndef] = p;
        d.def[2u * d.ndef + 1u] = t;
        d.ndef++;
        return true;
    }
    if (pe.x != te.x) return false;
    switch (pe.x) {
        case TK_ERROR: return true;
        case TK_PARAM: return pe.y == te.y;
        case TK_FOREIGN:
        case TK_INT:
        case TK_UINT:
        case TK_FLOAT:
        case TK_BOOL:
        case TK_CHAR:
        case TK_STR:
        case TK_NEVER: return false;
        case TK_ADT:
        case TK_FN_DEF:
        case TK_CLOSURE:
        case TK_ALIAS_OPAQUE:
        case TK_ALIAS_INHERENT:
        case TK_ALIAS_FREE:
            if (pe.y != te.y) return false;
            break;
        case TK_FN_PTR:
            if (elem(d.c, pe.y, 0u) != elem(d.c, te.y, 0u)) return false;
            break;
        case TK_DYN: {
            uint pa = elem(d.c, pe.y, 1u), ta = elem(d.c, te.y, 1u);
            if (elem(d.c, pe.y, 0u) != elem(d.c, te.y, 0u) || pa != ta) return false;
            for (uint i = 0u; i < pa; i++) {
                if (elem(d.c, pe.y, 2u + i) != elem(d.c, te.y, 2u + i)) return false;
            }
            if (dyn_nargs(d.c, pe.y) != dyn_nargs(d.c, te.y)) return false;
            break;
        }
        default: break;
    }
    uint n = nkids(d.c, p);
    if (n != nkids(d.c, t)) return false;
    for (uint i = n; i > 0u; i--) {
        if (d.n == d.cap) {
            d.status |= S_STACK;
            return true;
        }
        d.st[2u * d.n] = kid(d.c, p, i - 1u);
        d.st[2u * d.n + 1u] = kid(d.c, t, i - 1u);
        d.n++;
    }
    return true;
}

// One thread per chunk. `stats` per chunk: status, steps, mismatches, max chain, deferred pairs, pairs left.
kernel void chk_drain(device const uint4* eb [[buffer(0)]],
                      device const uint4* ed [[buffer(1)]],
                      device const uint* pb [[buffer(2)]],
                      device const uint* pd [[buffer(3)]],
                      device uint* ivar [[buffer(4)]],
                      device uint* stack [[buffer(5)]],
                      device uint* occ [[buffer(6)]],
                      device uint* defer [[buffer(7)]],
                      device const Chunk* chunks [[buffer(8)]],
                      constant Glob& G [[buffer(9)]],
                      device uint* stats [[buffer(10)]],
                      uint tid [[thread_position_in_grid]]) {
    if (tid >= G.n_chunks) return;
    Chunk ch = chunks[tid];
    Dx d;
    d.c.eb = eb;
    d.c.ed = ed + ch.ent_off;
    d.c.pb = pb;
    d.c.pd = pd + ch.pool_off;
    d.c.ivar = ivar + ch.var_off;
    d.c.n_base = G.n_base;
    d.c.pool_blen = G.pool_blen;
    d.c.n_delta = ch.n_delta;
    d.c.pool_dlen = ch.pool_dlen;
    d.c.n_vars = ch.n_vars;
    d.c.bad = false;
    d.c.iters = 0u;
    d.iv = ivar + ch.var_off;
    d.st = stack + 2u * ch.stack_off;
    d.n = min(ch.n_eqs, ch.stack_cap);
    d.cap = ch.stack_cap;
    d.occ = occ + ch.occ_off;
    d.occ_cap = ch.occ_cap;
    d.def = defer + 2u * ch.def_off;
    d.ndef = 0u;
    d.def_cap = ch.def_cap;
    d.status = ch.n_eqs > ch.stack_cap ? S_STACK : 0u;
    d.max_chain = 0u;
    uint steps = 0u, mism = 0u;
    while (d.n > 0u && d.status == 0u) {
        if (steps == FUEL_GDRAIN) {
            d.status |= S_FUEL;
            break;
        }
        d.n--;
        uint p = d.st[2u * d.n], t = d.st[2u * d.n + 1u];
        steps++;
        if (!ustep(d, p, t)) mism++;
        if (d.c.bad) d.status |= S_BAD;
    }
    device uint* s = stats + tid * 8u;
    s[0] = d.status;
    s[1] = steps;
    s[2] = mism;
    s[3] = d.max_chain;
    s[4] = d.ndef;
    s[5] = d.n;
}
