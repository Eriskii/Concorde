// The GPU-resident check round (gpu/resident.rs mirrors this file function by function). Compiled after the generated
// header, the fuel helper (concorde_gpu::safety::FUEL_MSL), the resident header (gpu/resident_metal.rs) and
// check_common.metal.
//
// chk_drain_lanes: the drain, one lane per thread. A lane is one body's equality pairs of one chunk, in the CPU's
// order; inference variables never cross bodies, so lanes of one chunk bind disjoint variables of the chunk's table
// and no lane reads another's. Every loop step (pairs popped, variable chain links, const chain links, occurs-check
// pops, dyn auto-trait comparisons) takes one unit of the lane's fuel: `lim.x` at most, the first `lim.y` its own, the
// rest prepaid from the command buffer's pool (resident_metal::Limits). Running out, a full buffer or an out-of-range read sets a status
// bit and stops the lane; its body is then drained on the CPU.

#define L_FUEL 1u
#define L_STACK 2u
#define L_DEFER 4u
#define L_OCCURS 8u
#define L_BAD 16u

// Mirrors `resident_metal::LaneD`.
struct LaneD {
    uint chunk;
    uint stack_off;
    uint n;
    uint cap;
    uint occ_off;
    uint def_off;
    uint pad0;
    uint pad1;
};

struct Lx {
    Cx c;
    device uint* iv;
    device uint* st;
    uint n, cap;
    device uint* occ;
    device uint* def;
    uint ndef;
    GpuFuel f;
    uint status, fuel, steps, mism, max_stack, max_occurs, max_chain;
};

inline bool ltake(thread Lx& d) {
    if (!fuel_take(d.f)) {
        d.status |= L_FUEL;
        return false;
    }
    d.fuel++;
    return true;
}

inline uint livar(thread Lx& d, uint v) {
    if (v < d.c.n_vars) return d.iv[v];
    d.status |= L_BAD;
    return UNSET;
}

inline uint lnkids(thread Cx& c, uint t) {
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

inline uint lkid(thread Cx& c, uint t, uint j) {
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

// `Infer::shallow`.
inline uint lshallow(thread Lx& d, uint t) {
    uint n = 0u;
    for (;;) {
        uint4 e = ent(d.c, t);
        if (e.x != TK_INFER) break;
        uint b = livar(d, e.y);
        if (b == UNSET || !ltake(d)) break;
        t = b;
        n++;
    }
    d.max_chain = max(d.max_chain, n);
    return t;
}

// `[CK_INFER, v, ..]`: the variable of a const variable, or UNSET.
inline uint lconst_var(thread Cx& c, uint k) {
    uint l = k & ~CONST_TAG;
    return (list_len(c, l) >= 2u && elem(c, l, 0u) == CK_INFER) ? elem(c, l, 1u) : UNSET;
}

// The first element of a const's list, or UNSET for the empty list (the error const).
inline uint lconst_head(thread Cx& c, uint k) {
    uint l = k & ~CONST_TAG;
    return list_len(c, l) > 0u ? elem(c, l, 0u) : UNSET;
}

// `Infer::shallow_const`.
inline uint lshallow_const(thread Lx& d, uint k) {
    for (uint i = 0u; i < CONST_CHAIN; i++) {
        uint v = lconst_var(d.c, k);
        if (v == UNSET || v >= d.c.n_vars) break;
        uint b = d.iv[v];
        if (b == UNSET) break;
        k = b;
        if (!ltake(d)) break;
    }
    return k;
}

inline bool lclass_ok(thread Cx& c, uint cls, uint t) {
    uint k = kind_of(c, t);
    if (cls == 1u) return k == TK_INT || k == TK_UINT || k == TK_INFER || k == TK_ERROR;
    if (cls == 2u) return k == TK_FLOAT || k == TK_INFER || k == TK_ERROR;
    return true;
}

// `Infer::occurs` (a full work list or no fuel answers "occurs", with a status bit).
inline bool loccurs(thread Lx& d, uint v, uint t) {
    if ((ent(d.c, t).w & TF_HAS_INFER) == 0u) return false;
    uint on = 0u;
    d.occ[on++] = t;
    uint n = 0u;
    while (on > 0u) {
        uint x = d.occ[--on];
        n++;
        if (n > R_OCCURS_POPS) return true;
        if (!ltake(d)) return true;
        if (x == UNSET || x == 0u || (x & CONST_TAG) != 0u || (ent(d.c, x).w & TF_HAS_INFER) == 0u) continue;
        uint4 e = ent(d.c, x);
        if (e.x == TK_INFER) {
            if (e.y == v) return true;
            uint b = livar(d, e.y);
            if (b != UNSET) {
                if (on + 1u > LANE_OCC) {
                    d.status |= L_OCCURS;
                    return true;
                }
                d.occ[on++] = b;
            }
            continue;
        }
        uint k = lnkids(d.c, x);
        if (on + k > LANE_OCC) {
            d.status |= L_OCCURS;
            return true;
        }
        for (uint j = 0u; j < k; j++) d.occ[on++] = lkid(d.c, x, j);
        d.max_occurs = max(d.max_occurs, on);
    }
    return false;
}

inline void lbind(thread Lx& d, uint v, uint t) {
    if (v < d.c.n_vars) d.iv[v] = t;
    else d.status |= L_BAD;
}

inline bool lconst_err(thread Cx& c, uint k) {
    uint h = lconst_head(c, k);
    return h == UNSET || h == CK_ERROR;
}

// `Infer::step`: false on a mismatch.
bool lstep(thread Lx& d, uint p, uint t) {
    if (p == t) return true;
    if (p == UNSET || t == UNSET || p == 0u || t == 0u) return false;
    if (((p ^ t) & CONST_TAG) != 0u) {
        uint cc = (p & CONST_TAG) != 0u ? p : t;
        uint other = (p & CONST_TAG) != 0u ? t : p;
        uint h = lconst_head(d.c, cc);
        return h == UNSET || h == CK_ERROR || h == CK_INFER || kind_of(d.c, other) == TK_ERROR;
    }
    if ((p & CONST_TAG) != 0u) {
        p = lshallow_const(d, p);
        t = lshallow_const(d, t);
        if (p == t) return true;
        uint vp = lconst_var(d.c, p), vt = lconst_var(d.c, t);
        if (vp != UNSET && !lconst_err(d.c, t)) {
            lbind(d, vp, t);
            return true;
        }
        if (vt != UNSET && !lconst_err(d.c, p)) {
            lbind(d, vt, p);
            return true;
        }
        if (vp != UNSET || vt != UNSET) return true;
        uint p0 = lconst_head(d.c, p), t0 = lconst_head(d.c, t);
        if (p0 == UNSET || t0 == UNSET) return true;
        if (p0 == CK_ERROR || t0 == CK_ERROR || p0 == CK_UNEVAL || t0 == CK_UNEVAL) return true;
        uint pl = p & ~CONST_TAG, tl = t & ~CONST_TAG;
        return p0 == CK_PARAM && t0 == CK_PARAM && list_len(d.c, pl) >= 2u && list_len(d.c, tl) >= 2u &&
               elem(d.c, pl, 1u) == elem(d.c, tl, 1u);
    }
    p = lshallow(d, p);
    t = lshallow(d, t);
    if (p == t) return true;
    uint4 pe = ent(d.c, p), te = ent(d.c, t);
    bool pi = pe.x == TK_INFER, ti = te.x == TK_INFER;
    if (pi && ti) {
        uint cp = pe.z, ct = te.z;
        if (cp != 0u && ct != 0u && cp != ct) return false;
        // The more specific class wins; among equals the smaller id is the root.
        if (cp != ct) {
            if (cp < ct) lbind(d, pe.y, t);
            else lbind(d, te.y, p);
        } else if (pe.y > te.y) {
            lbind(d, pe.y, t);
        } else {
            lbind(d, te.y, p);
        }
        return true;
    }
    if (pi || ti) {
        uint4 v = pi ? pe : te;
        uint other = pi ? t : p;
        if (!lclass_ok(d.c, v.z, other) || loccurs(d, v.y, other)) return false;
        lbind(d, v.y, other);
        return true;
    }
    if (pe.x == TK_ALIAS_PROJ || te.x == TK_ALIAS_PROJ) {
        if (d.ndef == LANE_DEFER) {
            d.status |= L_DEFER;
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
            uint np = elem(d.c, pe.y, 1u), nt = elem(d.c, te.y, 1u);
            if (elem(d.c, pe.y, 0u) != elem(d.c, te.y, 0u) || np != nt) return false;
            for (uint i = 0u; i < np; i++) {
                if (!ltake(d) || elem(d.c, pe.y, 2u + i) != elem(d.c, te.y, 2u + i)) return false;
            }
            if (elem(d.c, pe.y, 2u + np) != elem(d.c, te.y, 2u + nt)) return false;
            break;
        }
        default: break;
    }
    uint n = lnkids(d.c, p);
    if (n != lnkids(d.c, t)) return false;
    if (d.n + n > d.cap) {
        d.status |= L_STACK;
        return true;
    }
    for (uint i = n; i > 0u; i--) {
        d.st[2u * d.n] = lkid(d.c, p, i - 1u);
        d.st[2u * d.n + 1u] = lkid(d.c, t, i - 1u);
        d.n++;
    }
    return true;
}

// One thread per lane. `out` per lane (LANE_OUT words): status, steps, mismatches, fuel, max stack, max occurs stack,
// max chain, deferred pairs.
kernel void chk_drain_lanes(device const uint4* eb [[buffer(0)]],
                            device const uint4* ed [[buffer(1)]],
                            device const uint* pb [[buffer(2)]],
                            device const uint* pd [[buffer(3)]],
                            device uint* ivar [[buffer(4)]],
                            device uint* stack [[buffer(5)]],
                            device uint* occ [[buffer(6)]],
                            device uint* defer [[buffer(7)]],
                            device const Chunk* chunks [[buffer(8)]],
                            constant Glob& G [[buffer(9)]],
                            device const LaneD* lanes [[buffer(10)]],
                            device uint* out [[buffer(11)]],
                            constant uint& n_lanes [[buffer(12)]],
                            constant uint2& lim [[buffer(13)]],
                            device atomic_uint* pool [[buffer(30)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid >= n_lanes) return;
    LaneD ln = lanes[tid];
    Chunk ch = chunks[ln.chunk];
    Lx d;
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
    d.st = stack + 2u * ln.stack_off;
    d.n = ln.n;
    d.cap = ln.cap;
    d.occ = occ + ln.occ_off;
    d.def = defer + 2u * ln.def_off;
    d.ndef = 0u;
    d.f = fuel_begin(pool, lim.x, lim.y);
    d.status = ln.n > ln.cap ? L_STACK : 0u;
    d.fuel = 0u;
    d.steps = 0u;
    d.mism = 0u;
    d.max_stack = ln.n;
    d.max_occurs = 0u;
    d.max_chain = 0u;
    while (d.status == 0u && d.n > 0u) {
        if (!ltake(d)) break;
        d.n--;
        uint p = d.st[2u * d.n], t = d.st[2u * d.n + 1u];
        d.steps++;
        if (!lstep(d, p, t)) d.mism++;
        if (d.c.bad) d.status |= L_BAD;
        d.max_stack = max(d.max_stack, d.n);
    }
    device uint* o = out + tid * LANE_OUT;
    o[0] = d.status;
    o[1] = d.steps;
    o[2] = d.mism;
    o[3] = d.fuel;
    o[4] = d.max_stack;
    o[5] = d.max_occurs;
    o[6] = d.max_chain;
    o[7] = d.ndef;
}
