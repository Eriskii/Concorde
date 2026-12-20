// Parallel unification (gpu/punify.rs mirrors this file): one pass of a drain over every queued pair of a round, one
// thread per pair. Compiled after the generated header, the fuel helper and the punify header (gpu/punify_metal.rs).
//
// A thread unifies its pair to the end on a stack of its own (P_STACK pairs); what does not fit, or is left when its
// fuel (P_FUEL loop steps, the first P_FREE its own, the rest from the command buffer's pool) runs out, goes to the
// next pass. Variables are bound by compare-and-swap of their root from UNSET; a thread that loses goes on with the
// winner's binding. Unbound roots link the larger key (general before integer/float class, then the id) to the
// smaller. Walking a chain of variable links points each link at the root. A mismatch, or a loose equality or an
// alias pair reached through a variable (order-dependent), marks the pair's drain: the host drains it again on the
// CPU. Bindings of a variable to a type with variables are listed and checked for cycles by chk_punify_cycles.

#define P_DONE 0u
#define P_LOOSE 1u
#define P_MISMATCH 2u
#define P_DEFER 3u
#define P_AGAIN 4u
#define P_FULL 5u

// status bits (ctl[0])
#define PS_OUT 1u
#define PS_DEFER 2u
#define PS_BOUND 4u

struct PPair { uint a, b, tag, drain; };   // tag: body slot (P_NO_BODY: none) | via << 31
struct PDrain { uint var_off, n_vars, body_off, n_bodies; };

struct Px {
    device const uint4* eb;
    device const uint* pb;
    uint n_types, pool_len;
    device atomic_uint* iv;
    uint n_vars;
    GpuFuel f;
    uint steps;
    bool bad;
    // The round's stamps of the drain's variables (bound in this round: == round), and the undo log of binds.
    device atomic_uint* stamp;
    uint round;
    uint var_off;
    uint body;
    device uint2* undo;
    device atomic_uint* ctl;
    uint undo_cap;
};

__attribute__((always_inline)) inline uint4 pent(thread Px& x, uint t) {
    if (t == UNSET || t == 0u || (t & CONST_TAG) != 0u) return uint4(0u);
    if (t < x.n_types) return x.eb[t];
    x.bad = true;
    return uint4(0u);
}

__attribute__((always_inline)) inline uint ppool(thread Px& x, uint i) {
    if (i < x.pool_len) return x.pb[i];
    x.bad = true;
    return 0u;
}

__attribute__((always_inline)) inline uint plen(thread Px& x, uint id) { return id == 0u ? 0u : ppool(x, id - 1u); }
__attribute__((always_inline)) inline uint pelem(thread Px& x, uint id, uint i) { return ppool(x, id + i); }

__attribute__((always_inline)) inline uint pvar_load(thread Px& x, uint v) {
    if (v >= x.n_vars) {
        x.bad = true;
        return UNSET;
    }
    return atomic_load_explicit(&x.iv[v], memory_order_relaxed);
}

// Binds variable `v` (compare-and-swap from UNSET); a bind is stamped with the round and logged with its body, so a
// marked body's binds can be undone (every bind starts from UNSET).
__attribute__((always_inline)) inline bool pcas(thread Px& x, uint v, uint t) {
    if (v >= x.n_vars) {
        x.bad = true;
        return false;
    }
    uint expected = UNSET;
    if (!atomic_compare_exchange_weak_explicit(&x.iv[v], &expected, t, memory_order_relaxed, memory_order_relaxed))
        return false;
    atomic_store_explicit(&x.stamp[v], x.round, memory_order_relaxed);
    uint k = atomic_fetch_add_explicit(&x.ctl[4], 1u, memory_order_relaxed);
    if (k < x.undo_cap) x.undo[k] = uint2(x.var_off + v, x.body);
    else atomic_fetch_or_explicit(&x.ctl[0], PS_OUT, memory_order_relaxed);
    return true;
}

__attribute__((always_inline)) inline bool ptake(thread Px& x) {
    if (!fuel_take(x.f)) return false;
    x.steps++;
    return true;
}

__attribute__((always_inline)) inline uint pnkids(thread Px& x, uint t) {
    uint4 e = pent(x, t);
    switch (e.x) {
        case TK_TUPLE: return plen(x, e.y);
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
        case TK_ALIAS_FREE: return (e.z != 0u && e.z != UNSET) ? plen(x, e.z) : 0u;
        case TK_FN_PTR: {
            uint n = plen(x, e.y);
            return n > 0u ? n - 1u : 0u;
        }
        case TK_DYN: {
            uint p = 2u + pelem(x, e.y, 1u);
            uint nargs = pelem(x, e.y, p);
            return nargs + pelem(x, e.y, p + 1u + nargs);
        }
        default: return 0u;
    }
}

__attribute__((always_inline)) inline uint pkid(thread Px& x, uint t, uint j) {
    uint4 e = pent(x, t);
    switch (e.x) {
        case TK_TUPLE: return pelem(x, e.y, j);
        case TK_ARRAY: return j == 0u ? e.y : (CONST_TAG | e.z);
        case TK_SLICE:
        case TK_PTR_CONST:
        case TK_PTR_MUT:
        case TK_REF:
        case TK_REF_MUT: return e.y;
        case TK_FN_PTR: return pelem(x, e.y, 1u + j);
        case TK_DYN: {
            uint p = 2u + pelem(x, e.y, 1u);
            uint nargs = pelem(x, e.y, p);
            if (j < nargs) return pelem(x, e.y, p + 1u + j);
            return pelem(x, e.y, p + 1u + nargs + 1u + 2u * (j - nargs) + 1u);
        }
        default: return pelem(x, e.z, j);
    }
}

// `Infer::shallow` without mutating `iv` (avoids relaxed path-compression racing `pcas`/`stamp`/`chk_punify_restore`);
// returns UNSET when fuel runs out.
__attribute__((always_inline)) inline uint pfind(thread Px& x, uint t) {
    uint y = t;
    for (;;) {
        uint4 e = pent(x, y);
        if (e.x != TK_INFER) break;
        uint b = pvar_load(x, e.y);
        if (b == UNSET) break;
        if (!ptake(x)) return UNSET;
        y = b;
    }
    return y;
}

// `[CK_INFER, v, ..]`: the variable, or UNSET.
__attribute__((always_inline)) inline uint pconst_var(thread Px& x, uint c) {
    uint l = c & ~CONST_TAG;
    return (plen(x, l) >= 2u && pelem(x, l, 0u) == CK_INFER) ? pelem(x, l, 1u) : UNSET;
}

__attribute__((always_inline)) inline uint pconst_head(thread Px& x, uint c) {
    uint l = c & ~CONST_TAG;
    return plen(x, l) > 0u ? pelem(x, l, 0u) : UNSET;
}

__attribute__((always_inline)) inline uint pshallow_const(thread Px& x, uint c) {
    for (uint i = 0u; i < P_CONST_CHAIN; i++) {
        uint v = pconst_var(x, c);
        if (v == UNSET || v >= x.n_vars) break;
        uint b = pvar_load(x, v);
        if (b == UNSET) break;
        c = b;
    }
    return c;
}

__attribute__((always_inline)) inline bool pclass_ok(thread Px& x, uint cls, uint t) {
    uint k = pent(x, t).x;
    if (cls == 1u) return k == TK_INT || k == TK_UINT || k == TK_INFER || k == TK_ERROR;
    if (cls == 2u) return k == TK_FLOAT || k == TK_INFER || k == TK_ERROR;
    return true;
}

// `Infer::occurs` against the table as it is; a full work list or no fuel answers "occurs".
__attribute__((always_inline)) inline bool poccurs(thread Px& x, uint v, uint t) {
    if ((pent(x, t).w & TF_HAS_INFER) == 0u) return false;
    uint occ[P_OCC];
    uint on = 0u;
    occ[on++] = t;
    uint n = 0u;
    while (on > 0u) {
        uint y = occ[--on];
        n++;
        if (n > P_OCCURS_POPS || !ptake(x)) return true;
        if (y == UNSET || y == 0u || (y & CONST_TAG) != 0u || (pent(x, y).w & TF_HAS_INFER) == 0u) continue;
        uint4 e = pent(x, y);
        if (e.x == TK_INFER) {
            if (e.y == v) return true;
            uint b = pvar_load(x, e.y);
            if (b != UNSET) {
                if (on == P_OCC) return true;
                occ[on++] = b;
            }
            continue;
        }
        uint k = pnkids(x, y);
        if (on + k > P_OCC) return true;
        for (uint j = 0u; j < k; j++) occ[on++] = pkid(x, y, j);
    }
    return false;
}

inline ulong pkey(uint cls, uint v) { return (ulong(cls == 0u ? 1u : 0u) << 32) | ulong(v); }

struct PSt { uint p, t, via; };

// One pair (`Infer::step`). Kids go onto `st`; a binding of a variable to a type with variables is reported in `bv`.
__attribute__((always_inline)) inline uint pstep(thread Px& x, uint p, uint t, thread PSt* st, thread uint& n, uint via,
                                                 thread uint& defp, thread uint& deft, thread uint& bv) {
    if (p == t) return P_DONE;
    if (p == UNSET || t == UNSET || p == 0u || t == 0u) return P_MISMATCH;
    if (((p ^ t) & CONST_TAG) != 0u) {
        uint c = (p & CONST_TAG) != 0u ? p : t;
        uint other = (p & CONST_TAG) != 0u ? t : p;
        uint h = pconst_head(x, c);
        return (h == UNSET || h == CK_ERROR || h == CK_INFER || pent(x, other).x == TK_ERROR) ? P_LOOSE
                                                                                                : P_MISMATCH;
    }
    if ((p & CONST_TAG) != 0u) {
        p = pshallow_const(x, p);
        t = pshallow_const(x, t);
        if (p == t) return P_DONE;
        uint vp = pconst_var(x, p), vt = pconst_var(x, t);
        uint hp = pconst_head(x, p), ht = pconst_head(x, t);
        bool ep = hp == UNSET || hp == CK_ERROR, et = ht == UNSET || ht == CK_ERROR;
        if (vp != UNSET && !et) return pcas(x, vp, t) ? P_DONE : P_AGAIN;
        if (vt != UNSET && !ep) return pcas(x, vt, p) ? P_DONE : P_AGAIN;
        if (vp != UNSET || vt != UNSET) return P_LOOSE;
        if (hp == UNSET || ht == UNSET) return P_LOOSE;
        if (hp == CK_ERROR || ht == CK_ERROR || hp == CK_UNEVAL || ht == CK_UNEVAL) return P_LOOSE;
        uint pl = p & ~CONST_TAG, tl = t & ~CONST_TAG;
        bool same = hp == CK_PARAM && ht == CK_PARAM && plen(x, pl) >= 2u && plen(x, tl) >= 2u &&
                    pelem(x, pl, 1u) == pelem(x, tl, 1u);
        return same ? P_LOOSE : P_MISMATCH;
    }
    p = pfind(x, p);
    t = pfind(x, t);
    if (p == UNSET || t == UNSET) return P_AGAIN;
    if (p == t) return P_DONE;
    uint4 pe = pent(x, p), te = pent(x, t);
    bool pi = pe.x == TK_INFER, ti = te.x == TK_INFER;
    if (pi && ti) {
        uint cp = pe.z, ct = te.z;
        if (cp != 0u && ct != 0u && cp != ct) return P_MISMATCH;
        bool plose = pkey(cp, pe.y) > pkey(ct, te.y);
        uint lose = plose ? pe.y : te.y;
        uint win = plose ? t : p;
        return pcas(x, lose, win) ? P_DONE : P_AGAIN;
    }
    if (pi || ti) {
        uint4 v = pi ? pe : te;
        uint other = pi ? t : p;
        if (!pclass_ok(x, v.z, other) || poccurs(x, v.y, other)) return P_MISMATCH;
        if (!pcas(x, v.y, other)) return P_AGAIN;
        if ((pent(x, other).w & TF_HAS_INFER) != 0u) bv = v.y;
        return P_DONE;
    }
    if (pe.x == TK_ALIAS_PROJ || te.x == TK_ALIAS_PROJ) {
        defp = p;
        deft = t;
        return P_DEFER;
    }
    if (pe.x != te.x) return P_MISMATCH;
    switch (pe.x) {
        case TK_ERROR: return P_LOOSE;
        case TK_PARAM: return pe.y == te.y ? P_LOOSE : P_MISMATCH;
        case TK_FOREIGN:
        case TK_INT:
        case TK_UINT:
        case TK_FLOAT:
        case TK_BOOL:
        case TK_CHAR:
        case TK_STR:
        case TK_NEVER: return P_MISMATCH;
        case TK_ADT:
        case TK_FN_DEF:
        case TK_CLOSURE:
        case TK_ALIAS_OPAQUE:
        case TK_ALIAS_INHERENT:
        case TK_ALIAS_FREE:
            if (pe.y != te.y) return P_MISMATCH;
            break;
        case TK_FN_PTR:
            if (pelem(x, pe.y, 0u) != pelem(x, te.y, 0u)) return P_MISMATCH;
            break;
        case TK_DYN: {
            uint np = pelem(x, pe.y, 1u), nt = pelem(x, te.y, 1u);
            if (pelem(x, pe.y, 0u) != pelem(x, te.y, 0u) || np != nt) return P_MISMATCH;
            if (np > P_STACK) return P_FULL;
            for (uint i = 0u; i < np; i++) {
                if (pelem(x, pe.y, 2u + i) != pelem(x, te.y, 2u + i)) return P_MISMATCH;
            }
            uint ap = 2u + np;
            uint nargs = pelem(x, pe.y, ap);
            if (nargs != pelem(x, te.y, ap)) return P_MISMATCH;
            uint bp = ap + 1u + nargs;
            uint nassoc = pelem(x, pe.y, bp);
            if (nassoc != pelem(x, te.y, bp)) return P_MISMATCH;
            if (nassoc > P_STACK) return P_FULL;
            for (uint i = 0u; i < nassoc; i++) {
                if (pelem(x, pe.y, bp + 1u + 2u * i) != pelem(x, te.y, bp + 1u + 2u * i)) return P_MISMATCH;
            }
            break;
        }
        default: break;
    }
    uint k = pnkids(x, p);
    if (k != pnkids(x, t)) return P_MISMATCH;
    if (n + k > P_STACK) return P_FULL;
    for (uint i = k; i > 0u; i--) {
        st[n].p = pkid(x, p, i - 1u);
        st[n].t = pkid(x, t, i - 1u);
        st[n].via = via;
        n++;
    }
    return P_DONE;
}

// ctl: [0] status, [1] pairs out, [2] deferred, [3] bound, [4] binds logged; `outs` gets the pairs left for the next
// pass.
kernel void chk_punify(device const uint4* eb [[buffer(0)]],
                       device const uint* pb [[buffer(1)]],
                       device atomic_uint* ivar [[buffer(2)]],
                       device const PDrain* drains [[buffer(3)]],
                       device const PPair* ins [[buffer(4)]],
                       device const uint* n_in [[buffer(5)]],
                       device PPair* outs [[buffer(6)]],
                       device atomic_uint* ctl [[buffer(7)]],
                       device uint4* deferred [[buffer(8)]],
                       device uint4* bound [[buffer(9)]],
                       device uint* marks [[buffer(10)]],
                       constant uint4& caps [[buffer(11)]],   // n_types, pool_len, out cap, defer/bound cap
                       device atomic_uint* stamp [[buffer(14)]],
                       constant uint4& caps2 [[buffer(15)]],  // x: round, y: undo cap
                       device uint2* undo [[buffer(16)]],
                       device atomic_uint* pool [[buffer(30)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= n_in[0]) return;
    PPair q = ins[tid];
    PDrain d = drains[q.drain];
    uint body = q.tag & 0x7FFFFFFFu;
    Px x;
    x.eb = eb;
    x.pb = pb;
    x.n_types = caps.x;
    x.pool_len = caps.y;
    x.iv = ivar + d.var_off;
    x.n_vars = d.n_vars;
    x.f = fuel_begin(pool, P_FUEL, P_FREE);
    x.steps = 0u;
    x.bad = false;
    x.stamp = stamp + d.var_off;
    x.round = caps2.x;
    x.var_off = d.var_off;
    x.body = body;
    x.undo = undo;
    x.ctl = ctl;
    x.undo_cap = caps2.y;
    PSt st[P_STACK];
    uint n = 0u;
    st[n].p = q.a;
    st[n].t = q.b;
    st[n].via = q.tag >> 31;
    n++;
    bool mark = false;
    while (n > 0u) {
        if (!ptake(x)) break;
        n--;
        uint p = st[n].p, t = st[n].t;
        uint via = st[n].via | ((pent(x, p).x == TK_INFER || pent(x, t).x == TK_INFER) ? 1u : 0u);
        uint dp = 0u, dt = 0u, bv = UNSET;
        uint r = pstep(x, p, t, st, n, via, dp, dt, bv);
        if (x.bad) {
            mark = true;
            break;
        }
        if (r == P_LOOSE) {
            mark = mark || via != 0u;
        } else if (r == P_MISMATCH) {
            mark = true;
        } else if (r == P_DEFER) {
            mark = mark || via != 0u;
            uint k = atomic_fetch_add_explicit(&ctl[2], 1u, memory_order_relaxed);
            if (k < caps.w) deferred[k] = uint4(dp, dt, body, q.drain);
            else atomic_fetch_or_explicit(&ctl[0], PS_DEFER, memory_order_relaxed);
        } else if (r == P_AGAIN || r == P_FULL) {
            // A compare-and-swap lost (go on with the winner's binding) or no room for the kids (next pass).
            st[n].p = p;
            st[n].t = t;
            st[n].via = via;
            n++;
            if (r == P_FULL) break;
        }
        if (bv != UNSET) {
            uint k = atomic_fetch_add_explicit(&ctl[3], 1u, memory_order_relaxed);
            if (k < caps.w) bound[k] = uint4(bv, body, q.drain, 0u);
            else atomic_fetch_or_explicit(&ctl[0], PS_BOUND, memory_order_relaxed);
        }
    }
    // Left on the stack: the next pass.
    for (uint i = 0u; i < n; i++) {
        uint k = atomic_fetch_add_explicit(&ctl[1], 1u, memory_order_relaxed);
        if (k < caps.z) {
            PPair o;
            o.a = st[i].p;
            o.b = st[i].t;
            o.tag = body | (st[i].via << 31);
            o.drain = q.drain;
            outs[k] = o;
        } else {
            atomic_fetch_or_explicit(&ctl[0], PS_OUT, memory_order_relaxed);
            mark = true;
        }
    }
    if (mark && body != P_NO_BODY) marks[body] = 1u;
}

// After the passes: a variable bound to a type that reaches it again (a cycle two threads closed together) marks its
// drain. One thread per binding listed by chk_punify.
kernel void chk_punify_cycles(device const uint4* eb [[buffer(0)]],
                              device const uint* pb [[buffer(1)]],
                              device atomic_uint* ivar [[buffer(2)]],
                              device const PDrain* drains [[buffer(3)]],
                              device const uint4* bound [[buffer(9)]],
                              device uint* marks [[buffer(10)]],
                              constant uint4& caps [[buffer(11)]],
                              device const uint* ctl [[buffer(7)]],
                              device atomic_uint* pool [[buffer(30)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= min(ctl[3], caps.w)) return;
    uint4 b = bound[tid];
    PDrain d = drains[b.z];
    Px x;
    x.eb = eb;
    x.pb = pb;
    x.n_types = caps.x;
    x.pool_len = caps.y;
    x.iv = ivar + d.var_off;
    x.n_vars = d.n_vars;
    x.f = fuel_begin(pool, P_FUEL, P_FREE);
    x.steps = 0u;
    x.bad = false;
    x.undo_cap = 0u;
    uint t = pvar_load(x, b.x);
    if (b.y != P_NO_BODY && ((t != UNSET && pent(x, t).x != TK_INFER && poccurs(x, b.x, t)) || x.bad)) marks[b.y] = 1u;
}

// Between passes (one thread): the pairs the pass left become the next pass's input, and its threadgroups.
kernel void chk_punify_args(device atomic_uint* ctl [[buffer(7)]],
                            device uint* n_next [[buffer(12)]],
                            device uint* args [[buffer(13)]],
                            constant uint4& caps [[buffer(11)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    uint n = min(atomic_load_explicit(&ctl[1], memory_order_relaxed), caps.z);
    n_next[0] = n;
    args[0] = (n + 63u) / 64u;
    args[1] = 1u;
    args[2] = 1u;
    atomic_store_explicit(&ctl[1], 0u, memory_order_relaxed);
}

// A marked body's binds are undone (every bind started from UNSET): one thread per logged bind.
kernel void chk_punify_restore(device uint* ivar [[buffer(2)]],
                               device const uint* ctl [[buffer(7)]],
                               device const uint* marks [[buffer(10)]],
                               constant uint4& caps2 [[buffer(15)]],
                               device const uint2* undo [[buffer(16)]],
                               uint tid [[thread_position_in_grid]]) {
    if (tid >= min(ctl[4], caps2.y)) return;
    uint2 u = undo[tid];
    if (u.y != P_NO_BODY && marks[u.y] != 0u) ivar[u.x] = UNSET;
}
