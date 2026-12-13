// K2, method probing as a join (`src/gpu2/probe.rs` is the twin, step for step: `decide`, `chain`, `xform`).
// One thread per method call. Every loop step (a halving of a binary search, a candidate, a dedup compare, a matcher
// step, a kid pushed) is counted in `tests` and charged to the thread's `GpuFuel` (no free steps, the buffer's pool):
// a thread whose fuel runs out writes `P_DRY` and stops. Header (`probe_metal::header`): the type kinds and limits.
// No out-of-line functions.

struct PParams {
    uint n;
    uint boxed;
    uint n_dr;
    uint n_sl;
    uint n_ih;
    uint n_mb;
    uint cap;
    uint n_defs;
};

#define P_NO 0u
#define P_YES 1u
#define P_CPU 2u
#define P_DRYM 3u

inline uint p_list_len(device const uint* pool, uint l) { return pool[l - 1u]; }

// The first index at or after (khi, klo) of keys sorted by (hi, lo); `hi` null: by `lo` only.
inline uint p_lower(bool pairs, device const uint* hi_k, device const uint* lo_k, uint n, uint khi, uint klo,
                    thread GpuFuel& f, thread uint& tests, thread bool& dry) {
    uint lo = 0u, hi = n;
    while (lo < hi) {
        tests++;
        if (!fuel_take(f)) { dry = true; return 0u; }
        uint mid = (lo + hi) / 2u;
        bool less = pairs ? (hi_k[mid] < khi || (hi_k[mid] == khi && lo_k[mid] < klo)) : lo_k[mid] < klo;
        if (less) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

inline uint4 p_ent(device const uint* ents, uint t, uint4 virt) {
    if (t == P_VIRT) return virt;
    return uint4(ents[4u * t], ents[4u * t + 1u], ents[4u * t + 2u], ents[4u * t + 3u]);
}

inline uint p_simp(device const uint* pool, uint4 e) {
    switch (e.x) {
        case TK_BOOL: return 1u << 24;
        case TK_CHAR: return 2u << 24;
        case TK_STR: return 3u << 24;
        case TK_NEVER: return 4u << 24;
        case TK_INT: return (5u << 24) | e.y;
        case TK_UINT: return (6u << 24) | e.y;
        case TK_FLOAT: return (7u << 24) | e.y;
        case TK_TUPLE: return (8u << 24) | p_list_len(pool, e.y);
        case TK_ARRAY: return 9u << 24;
        case TK_SLICE: return 10u << 24;
        case TK_PTR_CONST: return 11u << 24;
        case TK_PTR_MUT: return (11u << 24) | 1u;
        case TK_REF: return 12u << 24;
        case TK_REF_MUT: return (12u << 24) | 1u;
        case TK_FN_PTR: return (13u << 24) | (p_list_len(pool, e.y) - 2u);
        case TK_ADT: return (14u << 24) | (e.y & 0xFFFFFFu);
        case TK_FOREIGN: return (15u << 24) | (e.y & 0xFFFFFFu);
        case TK_DYN: return (16u << 24) | (pool[e.y] & 0xFFFFFFu);
        case TK_FN_DEF: return (17u << 24) | (e.y & 0xFFFFFFu);
        case TK_CLOSURE: return (18u << 24) | (e.y & 0xFFFFFFu);
        default: return 0xFFFFFFFFu;
    }
}

inline bool p_adt_like(uint k) {
    return k == TK_FN_DEF || k == TK_CLOSURE || k == TK_ADT || k == TK_ALIAS_PROJ || k == TK_ALIAS_OPAQUE ||
           k == TK_ALIAS_INHERENT || k == TK_ALIAS_FREE;
}

// `Tcx::kids` of an entry: how many, and the i-th.
inline uint p_nkids(device const uint* pool, uint4 e) {
    uint k = e.x;
    if (k == TK_TUPLE) return p_list_len(pool, e.y);
    if (k == TK_ARRAY) return 2u;
    if (k == TK_SLICE || k == TK_PTR_CONST || k == TK_PTR_MUT || k == TK_REF || k == TK_REF_MUT) return 1u;
    if (p_adt_like(k)) return (e.z != 0u && e.z != P_UNSET) ? p_list_len(pool, e.z) : 0u;
    if (k == TK_FN_PTR) return p_list_len(pool, e.y) - 1u;
    if (k == TK_DYN) {
        uint l = e.y, na = pool[l + 1u], p = 2u + na, nargs = pool[l + p], q = p + 1u + nargs;
        return nargs + pool[l + q];
    }
    return 0u;
}

inline uint p_kid(device const uint* pool, uint4 e, uint i) {
    uint k = e.x;
    if (k == TK_TUPLE) return pool[e.y + i];
    if (k == TK_ARRAY) return i == 0u ? e.y : (P_CONST | e.z);
    if (k == TK_SLICE || k == TK_PTR_CONST || k == TK_PTR_MUT || k == TK_REF || k == TK_REF_MUT) return e.y;
    if (p_adt_like(k)) return pool[e.z + i];
    if (k == TK_FN_PTR) return pool[e.y + 1u + i];
    // DYN: the arguments, then the bindings' terms.
    uint l = e.y, na = pool[l + 1u], p = 2u + na, nargs = pool[l + p], q = p + 1u + nargs;
    return i < nargs ? pool[l + p + 1u + i] : pool[l + q + 1u + 2u * (i - nargs) + 1u];
}

// The first word of a const (its kind; the error const for the empty list).
inline uint p_cfirst(device const uint* pool, uint c) {
    uint l = c & ~P_CONST;
    return pool[l - 1u] == 0u ? CK_ERROR : pool[l];
}

// `xform` of the twin: does `input0` (over `ng` parameters) accept `adj`?
inline uint p_xform(device const uint* ents, device const uint* pool, uint input0, uint ng, uint adj, uint4 virt,
                    thread GpuFuel& f, thread uint& tests) {
    if (ng > P_MAX_GEN) return P_CPU;
    uint ka = p_ent(ents, adj, virt).x;
    if ((ka == TK_ALIAS_PROJ || ka == TK_ALIAS_OPAQUE) && p_ent(ents, input0, virt).x != TK_PARAM) return P_NO;
    uint pbind[P_MAX_GEN];
    for (uint i = 0u; i < P_MAX_GEN; i++) pbind[i] = P_UNSET;
    uint sp_p[P_MAX_STACK], sp_t[P_MAX_STACK];
    bool sp_pat[P_MAX_STACK];
    sp_p[0] = input0; sp_t[0] = adj; sp_pat[0] = true;
    uint sp = 1u, fuel = P_MATCH_FUEL;
    while (sp > 0u) {
        tests++;
        if (!fuel_take(f)) return P_DRYM;
        if (fuel == 0u) return P_CPU;
        fuel--;
        sp--;
        uint p = sp_p[sp], t = sp_t[sp];
        bool pat = sp_pat[sp];
        if (p == t) {
            bool hp = false;
            if (pat && p != P_UNSET && p != 0u) {
                hp = (p & P_CONST) != 0u ? p_cfirst(pool, p) == CK_PARAM
                                         : (p_ent(ents, p, virt).w & TF_HAS_PARAM) != 0u;
            }
            if (!hp) continue;
        }
        if (p == P_UNSET || t == P_UNSET || p == 0u || t == 0u) return P_NO;
        if (((p ^ t) & P_CONST) != 0u) {
            uint c = (p & P_CONST) != 0u ? p : t, o = (p & P_CONST) != 0u ? t : p;
            uint fc = p_cfirst(pool, c);
            if (fc == CK_ERROR || fc == CK_INFER || p_ent(ents, o, virt).x == TK_ERROR) continue;
            return P_NO;
        }
        if ((p & P_CONST) != 0u) {
            uint pf = p_cfirst(pool, p), tf_ = p_cfirst(pool, t);
            if (pat && pf == CK_PARAM) {
                uint idx = pool[(p & ~P_CONST) + 1u];
                if (idx >= ng) return P_NO;
                if (pbind[idx] == P_UNSET) { pbind[idx] = t; }
                else {
                    if (sp == P_MAX_STACK) return P_CPU;
                    sp_p[sp] = pbind[idx]; sp_t[sp] = t; sp_pat[sp] = false; sp++;
                }
                continue;
            }
            if (pf == CK_ERROR || pf == CK_UNEVAL || pf == CK_INFER || tf_ == CK_ERROR || tf_ == CK_UNEVAL ||
                tf_ == CK_INFER) continue;
            return P_NO;
        }
        uint4 pe = p_ent(ents, p, virt), te = p_ent(ents, t, virt);
        if (pat && pe.x == TK_PARAM) {
            uint idx = pe.y;
            if (idx >= ng) return P_NO;
            if (pbind[idx] == P_UNSET) { pbind[idx] = t; }
            else {
                if (sp == P_MAX_STACK) return P_CPU;
                sp_p[sp] = pbind[idx]; sp_t[sp] = t; sp_pat[sp] = false; sp++;
            }
            continue;
        }
        if (pe.x == TK_INFER || te.x == TK_INFER) return P_CPU;
        if (pe.x == TK_ALIAS_PROJ || te.x == TK_ALIAS_PROJ) continue;
        if (pe.x != te.x) return P_NO;
        uint k = pe.x;
        if (k == TK_PARAM) return P_NO;
        if (k == TK_ERROR) continue;
        if (k == TK_FOREIGN || k == TK_INT || k == TK_UINT || k == TK_FLOAT || k == TK_BOOL || k == TK_CHAR ||
            k == TK_STR || k == TK_NEVER) return P_NO;
        if ((k == TK_ADT || k == TK_FN_DEF || k == TK_CLOSURE || k == TK_ALIAS_OPAQUE || k == TK_ALIAS_INHERENT ||
             k == TK_ALIAS_FREE) && pe.y != te.y) return P_NO;
        if (k == TK_FN_PTR && (pool[pe.y] != pool[te.y] || pe.z != te.z)) return P_NO;
        if (k == TK_DYN) {
            if (pe.z != te.z) return P_NO;
            uint lp = pe.y, lt = te.y;
            uint nap = pool[lp + 1u], nat = pool[lt + 1u];
            uint pp = 2u + nap, pt = 2u + nat;
            uint nargp = pool[lp + pp], nargt = pool[lt + pt];
            uint qp = pp + 1u + nargp, qt = pt + 1u + nargt;
            uint nbp = pool[lp + qp], nbt = pool[lt + qt];
            if (pool[lp] != pool[lt] || nargp != nargt || nbp != nbt) return P_NO;
            if (nap != nat) return P_CPU;
            for (uint i = 0u; i < nap && i < 64u; i++) {
                if (pool[lp + 2u + i] != pool[lt + 2u + i]) return P_CPU;
            }
            for (uint i = 0u; i < nbp && i < 64u; i++) {
                if (pool[lp + qp + 1u + 2u * i] != pool[lt + qt + 1u + 2u * i]) return P_NO;
            }
        }
        uint np = p_nkids(pool, pe), nt = p_nkids(pool, te);
        if (np != nt) return P_NO;
        if (sp + np > P_MAX_STACK) return P_CPU;
        for (uint j = np; j > 0u; j--) {
            tests++;
            if (!fuel_take(f)) return P_DRYM;
            sp_p[sp] = p_kid(pool, pe, j - 1u);
            sp_t[sp] = p_kid(pool, te, j - 1u);
            sp_pat[sp] = pat;
            sp++;
        }
    }
    return P_YES;
}

kernel void g2p_probe(device const uint* ents [[buffer(0)]], device const uint* pool [[buffer(1)]],
                      device const uint* recv [[buffer(2)]], device const uint* name [[buffer(3)]],
                      device const uint* env [[buffer(4)]], device const uint* flags [[buffer(5)]],
                      device const uint* scope_off [[buffer(6)]], device const uint* scope [[buffer(7)]],
                      device const uint* dr_env [[buffer(8)]], device const uint* dr_ty [[buffer(9)]],
                      device const uint* dr_val [[buffer(10)]], device const uint* sl_key [[buffer(11)]],
                      device const uint* sl_val [[buffer(12)]], device const uint* ih_simp [[buffer(13)]],
                      device const uint* ih_name [[buffer(14)]], device const uint* ih_off [[buffer(15)]],
                      device const uint* ih_impl [[buffer(16)]], device const uint* ih_item [[buffer(17)]],
                      device const uint* mb_name [[buffer(18)]], device const uint* mb_off [[buffer(19)]],
                      device const uint* mb_trait [[buffer(20)]], device const uint* mb_item [[buffer(21)]],
                      device const uint* def_input0 [[buffer(22)]], device const uint* def_ngen [[buffer(23)]],
                      device uint* out [[buffer(24)]], constant PParams& prm [[buffer(25)]],
                      device atomic_uint* status [[buffer(26)]], device atomic_uint* fpool [[buffer(30)]],
                      uint c [[thread_position_in_grid]]) {
    if (c >= prm.n) return;
    device uint* o = out + c * P_OUT;
    for (uint i = 0u; i < P_OUT; i++) o[i] = 0u;
    if ((flags[c] & (P_FLAG_BAD | P_FLAG_INFER)) != 0u) { o[0] = P_ST_CPU; return; }
    GpuFuel f = fuel_begin_chunk(fpool, prm.cap, 0u, 64u);
    uint tests = 0u;
    bool dry = false;
    // The autoderef chain.
    uint ch[P_MAX_STEPS];
    uint nch = 1u, t = recv[c], ev = env[c];
    ch[0] = t;
    bool stuck = false;
    for (uint k = 0u; k < 10u && !dry; k++) {
        tests++;
        if (!fuel_take(f)) { dry = true; break; }
        uint4 e = p_ent(ents, t, uint4(0u));
        uint next = P_UNSET;
        if (e.x == TK_REF || e.x == TK_REF_MUT) {
            next = e.y;
        } else if (e.x == TK_ADT && e.y == prm.boxed) {
            if (e.z != 0u && pool[e.z - 1u] > 0u) next = pool[e.z];
        } else if (e.x == TK_ADT || e.x == TK_PARAM || e.x == TK_ALIAS_PROJ || e.x == TK_ALIAS_OPAQUE) {
            uint i = p_lower(true, dr_env, dr_ty, prm.n_dr, ev, t, f, tests, dry);
            if (!dry && i < prm.n_dr && dr_env[i] == ev && dr_ty[i] == t && dr_val[i] != P_UNSET) next = dr_val[i];
        }
        if (dry || next == P_UNSET) break;
        if ((ents[4u * next + 3u] & TF_HAS_INFER) != 0u) { stuck = true; break; }
        ch[nch++] = next;
        t = next;
    }
    if (!dry && !stuck && ents[4u * t] == TK_ARRAY) {
        uint i = p_lower(false, sl_key, sl_key, prm.n_sl, 0u, t, f, tests, dry);
        if (!dry && i < prm.n_sl && sl_key[i] == t) ch[nch++] = sl_val[i];
    }
    if (dry) { o[0] = P_ST_DRY; o[7] = tests; atomic_fetch_or_explicit(status, 1u, memory_order_relaxed); return; }
    if (stuck) { o[0] = P_ST_CPU; o[7] = tests; return; }
    uint nm = name[c];
    // Inherent candidates of every step, each once.
    uint inh_imp[P_MAX_INH], inh_item[P_MAX_INH];
    uint ninh = 0u;
    bool over = false;
    for (uint si = 0u; si < nch && !dry && !over; si++) {
        uint sp = p_simp(pool, p_ent(ents, ch[si], uint4(0u)));
        uint i = p_lower(true, ih_simp, ih_name, prm.n_ih, sp, nm, f, tests, dry);
        if (dry || i >= prm.n_ih || ih_simp[i] != sp || ih_name[i] != nm) continue;
        for (uint j = ih_off[i]; j < ih_off[i + 1u] && !dry && !over; j++) {
            tests += 1u + ninh;
            for (uint m = 0u; m <= ninh && !dry; m++) {
                if (!fuel_take(f)) dry = true;
            }
            bool seen = false;
            for (uint m = 0u; m < ninh; m++) seen = seen || (inh_imp[m] == ih_impl[j] && inh_item[m] == ih_item[j]);
            if (!seen) {
                if (ninh == P_MAX_INH) { over = true; break; }
                inh_imp[ninh] = ih_impl[j];
                inh_item[ninh] = ih_item[j];
                ninh++;
            }
        }
    }
    // Trait candidates: this name's methods whose trait is in scope.
    uint tc_tr[P_MAX_TC], tc_item[P_MAX_TC];
    uint ntc = 0u;
    uint s0 = scope_off[c], sn = scope_off[c + 1u] - s0;
    if (!dry && !over) {
        uint i = p_lower(false, mb_name, mb_name, prm.n_mb, 0u, nm, f, tests, dry);
        if (!dry && i < prm.n_mb && mb_name[i] == nm) {
            for (uint j = mb_off[i]; j < mb_off[i + 1u] && !dry && !over; j++) {
                tests++;
                if (!fuel_take(f)) { dry = true; break; }
                uint x = p_lower(false, scope + s0, scope + s0, sn, 0u, mb_trait[j], f, tests, dry);
                if (!dry && x < sn && scope[s0 + x] == mb_trait[j]) {
                    if (ntc == P_MAX_TC) { over = true; break; }
                    tc_tr[ntc] = mb_trait[j];
                    tc_item[ntc] = mb_item[j];
                    ntc++;
                }
            }
        }
    }
    if (dry) { o[0] = P_ST_DRY; o[7] = tests; atomic_fetch_or_explicit(status, 1u, memory_order_relaxed); return; }
    if (over) { o[0] = P_ST_CPU; o[7] = tests; return; }
    o[4] = ninh;
    o[5] = ntc;
    o[8] = nch;
    for (uint i = 0u; i < nch; i++) o[17u + i] = ch[i];
    // Per step, by value, `&`, `&mut`: inherent first, then the trait candidates that match there.
    for (uint si = 0u; si < nch; si++) {
        uint s = ch[si];
        uint4 se = p_ent(ents, s, uint4(0u));
        for (uint mode = 0u; mode < 3u; mode++) {
            uint4 virt = uint4(mode == 1u ? TK_REF : TK_REF_MUT, s, 0u, se.w);
            uint adj = mode == 0u ? s : P_VIRT;
            for (uint m = 0u; m < ninh; m++) {
                uint it = inh_item[m];
                uint in0 = it < prm.n_defs ? def_input0[it] : P_UNSET;
                uint r = in0 == P_UNSET ? P_NO : p_xform(ents, pool, in0, def_ngen[it], adj, virt, f, tests);
                if (r == P_DRYM) { o[0] = P_ST_DRY; o[7] = tests; atomic_fetch_or_explicit(status, 1u, memory_order_relaxed); return; }
                if (r == P_YES) { o[0] = P_ST_INH; o[1] = si; o[2] = mode; o[3] = it; o[7] = tests; return; }
                if (r == P_CPU) { o[0] = P_ST_CPU; o[7] = tests; return; }
            }
            uint nh = 0u;
            for (uint m = 0u; m < ntc; m++) {
                uint it = tc_item[m];
                uint in0 = it < prm.n_defs ? def_input0[it] : P_UNSET;
                uint r = in0 == P_UNSET ? P_NO : p_xform(ents, pool, in0, def_ngen[it], adj, virt, f, tests);
                if (r == P_DRYM) { o[0] = P_ST_DRY; o[7] = tests; atomic_fetch_or_explicit(status, 1u, memory_order_relaxed); return; }
                if (r == P_YES) {
                    if (nh < P_MAX_HITS) { o[9u + 2u * nh] = tc_tr[m]; o[10u + 2u * nh] = it; }
                    nh++;
                }
                if (r == P_CPU) {
                    for (uint z = 9u; z < 17u; z++) o[z] = 0u;
                    o[0] = P_ST_CPU; o[7] = tests; return;
                }
            }
            if (nh > 0u) { o[0] = P_ST_NEED; o[1] = si; o[2] = mode; o[6] = nh; o[7] = tests; return; }
        }
        if (se.x == TK_PTR_MUT) { o[0] = P_ST_CPU; o[7] = tests; return; }
    }
    o[0] = P_ST_NONE;
    o[7] = tests;
}
