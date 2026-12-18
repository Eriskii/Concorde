// Binder signatures of fn pointer and trait object types: one thread per holder W node (a fn pointer type, a trait
// object, a bare trait object) walks the type's syntax and lists the region positions its own binder binds. The
// specification and CPU twin is `src/binder.rs` (`signature` over `ArenaSyntax`); every helper here mirrors one there,
// loop for loop, and `tests/binder.rs` checks the GPU's lists against the twin's on the std graph.
//
// `ty_binder` runs twice: mode 0 counts each holder's words (`bcount[w]`, 0 for the others), mode 1 (after an exclusive
// scan) writes them at `boff[w]` and the list request `lreq[w]`; `ty_binder_fin` stores the interned list (0 for none)
// in `wleaf[w].w`, where `ty_step_a` reads it as the `b` word of the holder's `FN_PTR` or `DYN` type.

#define BND_R 0x80000000u
#define BND_R_BOUND 0x8000FFFFu
#define BND_MAX_E 12u
#define BND_MAX_S 10u
#define BND_OVERFLOW 0xFFFFFFFFu
#define BND_DEFAULT 0xFFFFFFFEu
#define BND_SLOT_CAP 64u
// What a path names (`binder::PathKind`).
#define PK_OTHER 0u
#define PK_ADT 1u
#define PK_ALIAS 2u
#define PK_TRAIT 3u
// Region identities (`binder.rs`'s keys); KEY_NONE: not a variable of the root.
#define KEY_NONE 0u
#define KEY_NAMED 1u
#define KEY_FRESH 2u
#define KEY_STATIC 3u
#define KEY_FREE 4u
#define KEY_ERR 5u

struct BxKey {
    uint kind;
    uint a;
    uint b;
};

TY_INLINE BxKey bx_key(uint kind, uint a, uint b) {
    BxKey k = {kind, a, b};
    return k;
}

TY_INLINE bool bx_key_eq(BxKey x, BxKey y) {
    return x.kind == y.kind && x.a == y.a && x.b == y.b;
}

struct Bx {
    device const uint* head;
    device const uint* parent;
    device const uint* size;
    device const uint* payload;
    device const uint* ppos;
    device const uint* pres;
    device const uint* pflags;
    device const uint4* d0;
    device const uint4* ginfo;
    device const uint* wpos;
    device const uint4* wrec;
    device const uint* wkids;
    device const uint* wkaux;
    uint sym_static;
    uint sym_anon;
    uint root;
};

// (kind, lifetimes, nargs, auto) of what a path or bound names.
struct Pk {
    uint kind;
    uint lts;
    uint nargs;
    bool au;
};

TY_INLINE uint bx_kind(thread const Bx& x, uint n) { return kind_of(x.head[n]); }
TY_INLINE uint bx_flags(thread const Bx& x, uint n) { return flags_of(x.head[n]); }
TY_INLINE bool bx_is_ty(uint k) { return k >= K_TY_PATH && k <= K_TY_TYPEOF; }
TY_INLINE bool bx_is_scope(thread const Bx& x, uint n) {
    uint k = bx_kind(x, n);
    return k == K_TY_FN || (k == K_PATH_SEG && (bx_flags(x, n) & A_F_PAREN_ARGS) != 0u);
}

// Lifetime parameters of the item at node `item` (`ArenaSyntax::lifetimes`).
TY_INLINE uint bx_lifetimes(thread const Bx& x, uint item, thread TyFuel* fu) {
    uint c = item + 1u, end = item + x.size[item], fc = 0u;
    while (c < end) {
        FUEL_STEP(fu, fc, BND_GEN);
        if (bx_kind(x, c) == K_GENERICS) {
            uint y = c + 1u, yend = c + x.size[c], n = 0u, fy = 0u;
            while (y < yend) {
                FUEL_STEP(fu, fy, BND_GEN);
                if (bx_kind(x, y) == K_LIFETIME_PARAM) n++;
                y += x.size[y];
            }
            return n;
        }
        c += x.size[c];
    }
    return 0u;
}

// Out-of-line return structs (small, by-value `TyFuel`: docs/GPU-SAFETY.md, "Out-of-line calls").
struct BxPkF { Pk pk; TyFuel tf; };
struct BxU32F { uint v; TyFuel tf; };
struct BxParamF { uint lp; uint holder; TyFuel tf; };
struct BxKeyF { BxKey k; TyFuel tf; };
struct BxObjF { uint obj; uint nargs; TyFuel tf; };

// `ArenaSyntax::named`.
__attribute__((noinline)) BxPkF bx_named_ool(thread const Bx& x, uint n, TyFuel tf) {
    BxPkF r;
    r.pk = {PK_OTHER, 0u, 0u, false};
    r.tf = tf;
    uint p = x.ppos[n];
    if (p == NONE) return r;
    uint f = x.pflags[p], rv = x.pres[p];
    if ((f & (PF_REST_MASK | PF_UNRESOLVED | PF_QSELF)) != 0u || res_class(rv) != RC_DEF) return r;
    uint4 d = x.d0[res_payload(rv)];
    uint item = d.x, dk = d.y & 0xFFu;
    if (dk == DK_STRUCT || dk == DK_ENUM || dk == DK_UNION) { r.pk.kind = PK_ADT; r.pk.lts = bx_lifetimes(x, item, &r.tf); }
    else if (dk == DK_TY_ALIAS) { r.pk.kind = PK_ALIAS; r.pk.lts = bx_lifetimes(x, item, &r.tf); }
    else if (dk == DK_TRAIT) {
        r.pk.kind = PK_TRAIT;
        r.pk.lts = bx_lifetimes(x, item, &r.tf);
        r.pk.nargs = x.ginfo[item].x > 0u ? x.ginfo[item].x - 1u : 0u;
        r.pk.au = (flags_of(x.head[item]) & A_F_AUTO) != 0u;
    }
    return r;
}

TY_INLINE Pk bx_named(thread const Bx& x, uint n, thread TyFuel* fu) {
    BxPkF r = bx_named_ool(x, n, *fu);
    *fu = r.tf;
    return r.pk;
}

TY_INLINE Pk bx_path(thread const Bx& x, uint n, thread TyFuel* fu) {
    if ((bx_flags(x, n) & A_F_QSELF) != 0u) { Pk o = {PK_OTHER, 0u, 0u, false}; return o; }
    return bx_named(x, n, fu);
}

TY_INLINE Pk bx_bound(thread const Bx& x, uint n, thread TyFuel* fu) {
    Pk o = bx_named(x, n, fu);
    if (o.kind != PK_TRAIT) o.kind = PK_OTHER;
    return o;
}

// `ArenaSyntax::binding_rank`: the binding items are the aux words of the object's W node's kids.
__attribute__((noinline)) BxU32F bx_rank_ool(thread const Bx& x, uint obj, uint term, TyFuel tf) {
    BxU32F r = {0u, tf};
    uint w = x.wpos[obj];
    if (w == NONE) return r;
    uint4 wr = x.wrec[w];
    uint kid0 = wr.y, nk = wr.z, item = NONE;
    for (uint i = 0u, f = 0u; i < nk; i++) {
        FUEL_STEP(&r.tf, f, BND_RANK);
        uint ax = x.wkaux[kid0 + i], kd = ax >> 28;
        if ((kd == 2u || kd == 3u) && x.wrec[w + x.wkids[kid0 + i]].x == term) item = ax & 0x07FFFFFFu;
    }
    uint rank = 0u;
    for (uint i = 0u, f = 0u; i < nk; i++) {
        FUEL_STEP(&r.tf, f, BND_RANK);
        uint ax = x.wkaux[kid0 + i], kd = ax >> 28;
        if ((kd == 2u || kd == 3u) && (ax & 0x07FFFFFFu) < item) rank++;
    }
    r.v = rank;
    return r;
}

TY_INLINE uint bx_rank(thread const Bx& x, uint obj, uint term, thread TyFuel* fu) {
    BxU32F r = bx_rank_ool(x, obj, term, *fu);
    *fu = r.tf;
    return r.v;
}

// `Walk::index_of` with the predicate "a type" (`types_only`) or "a type or a const argument".
TY_INLINE uint bx_index_of(thread const Bx& x, uint p, uint c, bool types_only, thread TyFuel* fu) {
    uint y = p + 1u, end = p + x.size[p], i = 0u, f = 0u;
    while (y < end) {
        FUEL_STEP(fu, f, BND_KIDS);
        uint k = bx_kind(x, y);
        bool ok = bx_is_ty(k) || (!types_only && k == K_CONST_ARG);
        if (y == c) return ok ? i : NONE;
        if (ok) i++;
        y += x.size[y];
    }
    return NONE;
}

TY_INLINE uint bx_last_type_child(thread const Bx& x, uint p, thread TyFuel* fu) {
    uint y = p + 1u, end = p + x.size[p], last = NONE, f = 0u;
    while (y < end) {
        FUEL_STEP(fu, f, BND_KIDS);
        if (bx_is_ty(bx_kind(x, y))) last = y;
        y += x.size[y];
    }
    return last;
}

TY_INLINE uint bx_last_child_of(thread const Bx& x, uint p, uint kind, thread TyFuel* fu) {
    uint y = p + 1u, end = p + x.size[p], last = NONE, f = 0u;
    while (y < end) {
        FUEL_STEP(fu, f, BND_KIDS);
        if (bx_kind(x, y) == kind) last = y;
        y += x.size[y];
    }
    return last;
}

TY_INLINE uint bx_nth_lifetime(thread const Bx& x, uint seg, uint i, thread TyFuel* fu) {
    if (seg == NONE) return NONE;
    uint y = seg + 1u, end = seg + x.size[seg], j = 0u, f = 0u;
    while (y < end) {
        FUEL_STEP(fu, f, BND_KIDS);
        if (bx_kind(x, y) == K_LIFETIME) {
            if (j == i) return y;
            j++;
        }
        y += x.size[y];
    }
    return NONE;
}

// The principal bound of a `TY_DYN` (`Walk::principal`); `pk` gets what it names.
TY_INLINE uint bx_principal(thread const Bx& x, uint d, thread Pk& pk, thread TyFuel* fu) {
    uint y = d + 1u, end = d + x.size[d], f = 0u;
    while (y < end) {
        FUEL_STEP(fu, f, BND_KIDS);
        if (bx_kind(x, y) == K_TRAIT_BOUND && (bx_flags(x, y) & A_F_MAYBE) == 0u) {
            Pk b = bx_bound(x, y, fu);
            if (b.kind == PK_TRAIT && !b.au) { pk = b; return y; }
        }
        y += x.size[y];
    }
    pk.kind = PK_OTHER; pk.lts = 0u; pk.nargs = 0u; pk.au = false;
    return NONE;
}

// `Walk::find_param`: the `LIFETIME_PARAM` a lifetime named `sym` at `from` refers to (NONE: none), and its holder.
__attribute__((noinline)) BxParamF bx_find_param_ool(thread const Bx& x, uint sym, uint from, TyFuel tf) {
    BxParamF r = {NONE, NONE, tf};
    uint a = from, fu_ = 0u;
    for (;;) {
        FUEL_STEP(&r.tf, fu_, BND_UP);
        uint ka = bx_kind(x, a);
        if (ka == K_TY_FN || ka == K_TRAIT_BOUND) {
            uint b = a + 1u;
            if (b < a + x.size[a] && bx_kind(x, b) == K_BINDER) {
                uint y = b + 1u, end = b + x.size[b], f = 0u;
                while (y < end) {
                    FUEL_STEP(&r.tf, f, BND_KIDS);
                    if (bx_kind(x, y) == K_LIFETIME_PARAM && x.payload[y] == sym) {
                        r.lp = y;
                        r.holder = a;
                        return r;
                    }
                    y += x.size[y];
                }
            }
        }
        if (a == x.root) return r;
        a = x.parent[a];
    }
    return r;
}

TY_INLINE uint bx_find_param(thread const Bx& x, uint sym, uint from, thread uint& holder, thread TyFuel* fu) {
    BxParamF r = bx_find_param_ool(x, sym, from, *fu);
    holder = r.holder;
    *fu = r.tf;
    return r.lp;
}

TY_INLINE bool bx_owner_is_root(thread const Bx& x, uint h) {
    return h == x.root || (bx_kind(x, h) == K_TRAIT_BOUND && x.parent[h] == x.root);
}

TY_INLINE bool bx_scope_is_root(thread const Bx& x, uint s) {
    if (s == x.root) return true;
    if (bx_kind(x, s) != K_PATH_SEG) return false;
    uint q = x.parent[s];
    return q == x.root || (bx_kind(x, q) == K_TRAIT_BOUND && x.parent[q] == x.root);
}

TY_INLINE BxKey bx_named_ident(thread const Bx& x, uint lt, thread TyFuel* fu) {
    uint sym = x.payload[lt];
    if (sym == x.sym_static) return bx_key(KEY_STATIC, 0u, 0u);
    uint h;
    uint lp = bx_find_param(x, sym, lt, h, fu);
    return lp == NONE ? bx_key(KEY_FREE, sym, 0u) : bx_key(KEY_NAMED, lp, 0u);
}

TY_INLINE bool bx_elided(thread const Bx& x, uint lt) { return lt == NONE || x.payload[lt] == x.sym_anon; }

TY_INLINE BxKey bx_fresh(uint n, uint slot) { return bx_key(KEY_FRESH, n, slot & 0xFFFFu); }

TY_INLINE BxKey bx_root_named(thread const Bx& x, BxKey id) {
    if (id.kind != KEY_NAMED) return bx_key(KEY_NONE, 0u, 0u);
    uint lp = id.a;
    uint h = x.parent[x.parent[lp]];
    return bx_owner_is_root(x, h) ? id : bx_key(KEY_NONE, 0u, 0u);
}

TY_INLINE BxKey bx_ident(thread const Bx& x, uint n, uint slot, uint lt, thread TyFuel* fu) {
    return bx_elided(x, lt) ? bx_fresh(n, slot) : bx_named_ident(x, lt, fu);
}

TY_INLINE uint bx_ref_lifetime(thread const Bx& x, uint r) {
    uint c = r + 1u;
    return (c < r + x.size[r] && bx_kind(x, c) == K_LIFETIME) ? c : NONE;
}

TY_INLINE void bx_add(BxKey id, thread BxKey& d0, thread uint& nd) {
    if (nd == 0u) { d0 = id; nd = 1u; }
    else if (!bx_key_eq(id, d0)) nd = 2u;
}

// `Walk::elision`.
__attribute__((noinline)) BxKeyF bx_elision_ool(thread const Bx& x, uint scope, TyFuel tf) {
    BxKeyF res = {bx_key(KEY_NONE, 0u, 0u), tf};
    uint ret = (bx_flags(x, scope) & A_F_HAS_RET) != 0u ? bx_last_type_child(x, scope, &res.tf) : NONE;
    BxKey found = bx_key(KEY_NONE, 0u, 0u);
    uint nparams = 0u;
    uint c = scope + 1u, end = scope + x.size[scope], fc = 0u;
    while (c < end) {
        FUEL_STEP(&res.tf, fc, BND_KIDS);
        if (c != ret && bx_is_ty(bx_kind(x, c))) {
            BxKey d0 = bx_key(KEY_NONE, 0u, 0u);
            uint nd = 0u;
            uint m = c, mend = c + x.size[c], fm = 0u;
            while (m < mend) {
                FUEL_STEP(&res.tf, fm, BND_ELIDE);
                if (bx_is_scope(x, m)) { m += x.size[m]; continue; }
                uint km = bx_kind(x, m);
                if (km == K_TY_REF) {
                    bx_add(bx_ident(x, m, 0u, bx_ref_lifetime(x, m), &res.tf), d0, nd);
                } else if (km == K_TY_PATH) {
                    Pk pk = bx_path(x, m, &res.tf);
                    uint lts = pk.kind == PK_OTHER ? 0u : min(pk.lts, BND_SLOT_CAP);
                    uint seg = lts > 0u ? bx_last_child_of(x, m, K_PATH_SEG, &res.tf) : NONE;
                    for (uint i = 0u; i < lts; i++) {  // fuel: bounded (lts <= 64)
                        bx_add(bx_ident(x, m, i, bx_nth_lifetime(x, seg, i, &res.tf), &res.tf), d0, nd);
                    }
                } else if (km == K_TY_DYN) {
                    Pk pk;
                    uint tb = bx_principal(x, m, pk, &res.tf);
                    if (pk.kind == PK_TRAIT) {
                        uint seg = bx_last_child_of(x, tb, K_PATH_SEG, &res.tf);
                        uint lts = min(pk.lts, BND_SLOT_CAP);
                        for (uint i = 0u; i < lts; i++) {  // fuel: bounded (lts <= 64)
                            bx_add(bx_ident(x, m, i, bx_nth_lifetime(x, seg, i, &res.tf), &res.tf), d0, nd);
                        }
                    }
                    uint lb = bx_last_child_of(x, m, K_LIFETIME_BOUND, &res.tf);
                    if (lb != NONE) bx_add(bx_ident(x, m, 0xFFFFu, lb, &res.tf), d0, nd);
                }
                m += 1u;
            }
            if (nd > 0u) {
                nparams++;
                found = (nparams == 1u && nd == 1u) ? d0 : bx_key(KEY_ERR, 0u, 0u);
            }
        }
        c += x.size[c];
    }
    res.k = (nparams == 1u && found.kind != KEY_ERR) ? found : bx_key(KEY_NONE, 0u, 0u);
    return res;
}

TY_INLINE BxKey bx_elision(thread const Bx& x, uint scope, thread TyFuel* fu) {
    BxKeyF r = bx_elision_ool(x, scope, *fu);
    *fu = r.tf;
    return r.k;
}

// `Walk::elided_key`.
TY_INLINE BxKey bx_elided_key(thread const Bx& x, uint n, uint slot, thread TyFuel* fu) {
    uint cur = n, scope = NONE, f = 0u;
    for (;;) {
        FUEL_STEP(fu, f, BND_UP);
        if (cur == x.root) return bx_key(KEY_NONE, 0u, 0u);
        uint p = x.parent[cur];
        if (bx_is_scope(x, p)) { scope = p; break; }
        cur = p;
    }
    if (scope == NONE || !bx_scope_is_root(x, scope)) return bx_key(KEY_NONE, 0u, 0u);
    bool out = (bx_flags(x, scope) & A_F_HAS_RET) != 0u && cur == bx_last_type_child(x, scope, fu);
    if (!out) return bx_fresh(n, slot);
    BxKey e = bx_elision(x, scope, fu);
    return e.kind == KEY_FRESH ? e : bx_root_named(x, e);
}

// `Walk::region_key` for a lifetime written as `lt` (not `BND_DEFAULT`).
TY_INLINE BxKey bx_written_key(thread const Bx& x, uint n, uint slot, uint lt, thread TyFuel* fu) {
    if (!bx_elided(x, lt)) return bx_root_named(x, bx_named_ident(x, lt, fu));
    return bx_elided_key(x, n, slot, fu);
}

// `Walk::region_key`.
__attribute__((noinline)) BxKeyF bx_region_key_ool(thread const Bx& x, uint n, uint slot, uint lt, TyFuel tf) {
    BxKeyF r = {bx_key(KEY_NONE, 0u, 0u), tf};
    if (lt != BND_DEFAULT) { r.k = bx_written_key(x, n, slot, lt, &r.tf); return r; }
    if (n == x.root) return r;
    uint p = x.parent[n], f = 0u;
    while (p != x.root && bx_kind(x, p) == K_TY_PAREN) {
        FUEL_STEP(&r.tf, f, BND_UP);
        p = x.parent[p];
    }
    if (bx_kind(x, p) != K_TY_REF) return r;
    r.k = bx_written_key(x, p, 0u, bx_ref_lifetime(x, p), &r.tf);
    return r;
}

TY_INLINE BxKey bx_region_key(thread const Bx& x, uint n, uint slot, uint lt, thread TyFuel* fu) {
    BxKeyF r = bx_region_key_ool(x, n, slot, lt, *fu);
    *fu = r.tf;
    return r.k;
}

// `Walk::object_of`: the trait object of a segment's parent `q` (NONE: none) and its argument count.
__attribute__((noinline)) BxObjF bx_object_of_ool(thread const Bx& x, uint q, TyFuel tf) {
    BxObjF r = {NONE, 0u, tf};
    uint kq = bx_kind(x, q);
    if (kq == K_TY_PATH) {
        Pk pk = bx_path(x, q, &r.tf);
        if (pk.kind != PK_TRAIT) return r;
        r.obj = q;
        r.nargs = pk.nargs;
        return r;
    }
    if (kq == K_TRAIT_BOUND) {
        uint d = x.parent[q];
        if (d == NONE || bx_kind(x, d) != K_TY_DYN) return r;
        Pk pk = bx_bound(x, q, &r.tf);
        if (pk.kind != PK_TRAIT || pk.au) return r;
        r.obj = d;
        r.nargs = pk.nargs;
        return r;
    }
    return r;
}

TY_INLINE uint bx_object_of(thread const Bx& x, uint q, thread uint& nargs, thread TyFuel* fu) {
    BxObjF r = bx_object_of_ool(x, q, *fu);
    nargs = r.nargs;
    *fu = r.tf;
    return r.obj;
}

// `Walk::path_of`: the steps from the root to `n` into `path` (root first), their count in `len`; false when the path
// is not recorded. `over` is set when it is too long.
TY_INLINE bool bx_path_of(thread const Bx& x, uint n, thread uint* path, thread uint& len, thread bool& over, thread TyFuel* fu) {
    uint rev[BND_MAX_S + 2u];
    uint nr = 0u, cur = n, f = 0u;
    len = 0u;
    while (cur != x.root) {
        FUEL_STEP(fu, f, BND_UP);
        uint p = x.parent[cur];
        if (p == NONE) return false;
        uint kp = bx_kind(x, p);
        uint s0 = NONE, s1 = NONE;  // steps to push (s0 first; reversed later)
        if (kp == K_TY_PAREN || kp == K_TRAIT_BOUND || kp == K_TY_DYN) {
        } else if (kp == K_TY_REF || kp == K_TY_PTR || kp == K_TY_SLICE || kp == K_TY_ARRAY) {
            s0 = 0u;
        } else if (kp == K_TY_TUPLE || kp == K_TY_FN) {
            s0 = bx_index_of(x, p, cur, true, fu);
            if (s0 == NONE) return false;
        } else if (kp == K_TY_PATH) {
            if (bx_kind(x, cur) != K_PATH_SEG || cur != bx_last_child_of(x, p, K_PATH_SEG, fu)) return false;
            Pk pk = bx_path(x, p, fu);
            if (pk.kind != PK_ADT && pk.kind != PK_TRAIT) return false;
        } else if (kp == K_PATH_SEG) {
            uint q = x.parent[p];
            if (p != bx_last_child_of(x, q, K_PATH_SEG, fu)) return false;
            if ((bx_flags(x, p) & A_F_PAREN_ARGS) != 0u) {
                uint na;
                uint obj = bx_object_of(x, q, na, fu);
                if (obj == NONE) return false;
                if ((bx_flags(x, p) & A_F_HAS_RET) != 0u && cur == bx_last_type_child(x, p, fu)) {
                    s0 = 1u + bx_rank(x, obj, cur, fu);
                } else {
                    s0 = bx_index_of(x, p, cur, true, fu);
                    if (s0 == NONE) return false;
                    s1 = 0u;
                }
            } else if (bx_kind(x, cur) != K_ASSOC_BINDING) {
                s0 = bx_index_of(x, p, cur, false, fu);
                if (s0 == NONE) return false;
            }
        } else if (kp == K_ASSOC_BINDING) {
            if ((bx_flags(x, p) & (A_F_ASSOC_BOUND | A_F_HAS_ARGS)) != 0u) return false;
            uint seg = x.parent[p];
            uint na;
            uint obj = bx_object_of(x, x.parent[seg], na, fu);
            if (obj == NONE) return false;
            s0 = na + bx_rank(x, obj, cur, fu);
        } else {
            return false;
        }
        // As the twin: push, then fail past `BND_MAX_S` (`rev` has room for two more).
        if (s0 != NONE) rev[nr++] = s0;
        if (s1 != NONE) rev[nr++] = s1;
        if (nr > BND_MAX_S) { over = true; return false; }
        cur = p;
    }
    for (uint i = 0u; i < nr; i++) path[i] = rev[nr - 1u - i];  // fuel: bounded (nr <= BND_MAX_S + 1)
    len = nr;
    return true;
}

// One holder's entries (`signature`'s `ents`), at most `BND_MAX_E` of at most `BND_MAX_S` steps.
struct BxEnts {
    uint steps[BND_MAX_E][BND_MAX_S];
    uint n[BND_MAX_E];
    BxKey key[BND_MAX_E];
    uint count;
    bool over;
};

// `signature`'s `pos`: one region position.
TY_INLINE void bx_pos(thread const Bx& x, thread BxEnts& e, uint n, uint slot, uint lt, thread TyFuel* fu) {
    BxKey key = bx_region_key(x, n, slot, lt, fu);
    if (key.kind == KEY_NONE) return;
    uint path[BND_MAX_S + 2u];
    uint len;
    bool over = false;
    if (!bx_path_of(x, n, path, len, over, fu)) {
        if (over) e.over = true;
        return;
    }
    if (len >= BND_MAX_S || e.count == BND_MAX_E) { e.over = true; return; }
    uint i = e.count++;
    for (uint j = 0u; j < len; j++) e.steps[i][j] = path[j];  // fuel: bounded (len < BND_MAX_S)
    e.steps[i][len] = BND_R | slot;
    e.n[i] = len + 1u;
    e.key[i] = key;
}

// `steps` of entry a < entry b (lexicographic, a prefix first).
TY_INLINE bool bx_less(thread const BxEnts& e, uint a, uint b) {
    uint na = e.n[a], nb = e.n[b];
    for (uint j = 0u; j < na && j < nb; j++) {  // fuel: bounded (BND_MAX_S)
        if (e.steps[a][j] != e.steps[b][j]) return e.steps[a][j] < e.steps[b][j];
    }
    return na < nb;
}

// The holder's entries (`signature`): the scan of its subtree.
TY_INLINE void bx_collect(thread const Bx& x, thread BxEnts& e, thread TyFuel* fu) {
    e.count = 0u;
    e.over = false;
    uint root = x.root, end = root + x.size[root], n = root, f = 0u;
    while (n < end) {
        FUEL_STEP(fu, f, BND_SCAN);
        uint k = bx_kind(x, n);
        if (k == K_TY_REF) {
            bx_pos(x, e, n, 0u, bx_ref_lifetime(x, n), fu);
        } else if (k == K_TY_PATH) {
            Pk pk = bx_path(x, n, fu);
            if (pk.kind == PK_ADT || pk.kind == PK_TRAIT) {
                uint lts = min(pk.lts, BND_SLOT_CAP);
                uint seg = (lts > 0u || pk.kind == PK_TRAIT) ? bx_last_child_of(x, n, K_PATH_SEG, fu) : NONE;
                for (uint i = 0u; i < lts; i++) bx_pos(x, e, n, i, bx_nth_lifetime(x, seg, i, fu), fu);  // fuel: bounded (lts <= 64)
                if (pk.kind == PK_TRAIT) bx_pos(x, e, n, 0xFFFFu, BND_DEFAULT, fu);
            }
        } else if (k == K_TY_DYN) {
            Pk pk;
            uint tb = bx_principal(x, n, pk, fu);
            if (pk.kind == PK_TRAIT) {
                uint seg = bx_last_child_of(x, tb, K_PATH_SEG, fu);
                uint lts = min(pk.lts, BND_SLOT_CAP);
                for (uint i = 0u; i < lts; i++) bx_pos(x, e, n, i, bx_nth_lifetime(x, seg, i, fu), fu);  // fuel: bounded (lts <= 64)
            }
            uint lb = bx_last_child_of(x, n, K_LIFETIME_BOUND, fu);
            bx_pos(x, e, n, 0xFFFFu, lb == NONE ? BND_DEFAULT : lb, fu);
        }
        n += 1u;
    }
}

// The list's words into `out` (at most `BND_MAX_E * (1 + BND_MAX_S)`), or the count only (`out` null): entries sorted
// by their steps, variables numbered by first occurrence (`encode`).
TY_INLINE uint bx_encode(thread BxEnts& e, device uint* out) {
    if (e.over) {
        if (out) out[0] = BND_OVERFLOW;
        return 1u;
    }
    uint ord[BND_MAX_E];
    for (uint i = 0u; i < e.count; i++) ord[i] = i;  // fuel: bounded (BND_MAX_E)
    for (uint i = 1u; i < e.count; i++) {  // fuel: bounded (BND_MAX_E)
        uint v = ord[i], j = i;
        while (j > 0u && bx_less(e, v, ord[j - 1u])) {  // fuel: bounded (j <= BND_MAX_E)
            ord[j] = ord[j - 1u];
            j--;
        }
        ord[j] = v;
    }
    BxKey keys[BND_MAX_E];
    uint nk = 0u, q = 0u;
    for (uint t = 0u; t < e.count; t++) {  // fuel: bounded (BND_MAX_E)
        uint i = ord[t], var = nk;
        for (uint j = 0u; j < nk; j++) {  // fuel: bounded (BND_MAX_E)
            if (bx_key_eq(keys[j], e.key[i])) { var = j; break; }
        }
        if (var == nk) keys[nk++] = e.key[i];
        if (out) out[q] = (e.n[i] << 8) | var;
        q++;
        for (uint j = 0u; j < e.n[i]; j++) {  // fuel: bounded (BND_MAX_S)
            if (out) out[q] = e.steps[i][j];
            q++;
        }
    }
    return q;
}

TY_INLINE bool bx_holder(uint4 r, uint4 info) {
    return r.w == OP_FN_PTR || r.w == OP_DYN || (r.w == OP_PATH && info.z == 8u);
}

struct BinderParams {
    uint mode;  // 0: count, 1: emit
    uint cap;   // words of `bsc`
    uint sym_static;
    uint sym_anon;
};

kernel void ty_binder(
    device const uint* head    [[buffer(0)]],
    device const uint* parent  [[buffer(1)]],
    device const uint* size    [[buffer(2)]],
    device const uint* payload [[buffer(3)]],
    device const uint* ppos    [[buffer(4)]],
    device const uint* pres    [[buffer(5)]],
    device const uint* pflags  [[buffer(6)]],
    device const uint4* d0     [[buffer(7)]],
    device const uint4* ginfo  [[buffer(8)]],
    device const uint* wpos    [[buffer(9)]],
    device const uint4* wrec   [[buffer(10)]],
    device const uint4* winfo  [[buffer(11)]],
    device const uint* wkids   [[buffer(12)]],
    device const uint* wkaux   [[buffer(13)]],
    device uint* boff          [[buffer(14)]],
    device uint* bsc           [[buffer(15)]],
    device uint2* lreq         [[buffer(16)]],
    device atomic_uint* status [[buffer(17)]],
    constant BinderParams& bp  [[buffer(18)]],
    constant uint& nw          [[buffer(19)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint w [[thread_position_in_grid]]
) {
    if (w >= nw) return;
    uint4 r = wrec[w];
    bool holder = bx_holder(r, winfo[w]);
    if (bp.mode == 0u) boff[w] = 0u; else lreq[w] = uint2(0u, NO_REQ);
    if (!holder) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_binder, TY_CAP_ty_binder);
    thread TyFuel* fu = &tf;
    Bx x = {head, parent, size, payload, ppos, pres, pflags, d0, ginfo, wpos, wrec, wkids, wkaux,
            bp.sym_static, bp.sym_anon, r.x};
    BxEnts e;
    bx_collect(x, e, fu);
    if (bp.mode == 0u) {
        boff[w] = (e.count == 0u && !e.over) ? 0u : bx_encode(e, (device uint*)0);
        return;
    }
    if (e.count == 0u && !e.over) return;
    uint off = boff[w];
    uint n = bx_encode(e, (device uint*)0);
    if (off + n > bp.cap) {
        atomic_fetch_or_explicit(&status[0], 1024u, memory_order_relaxed);
        return;
    }
    bx_encode(e, bsc + off);
    lreq[w] = uint2(off, n);
}

// The interned list of each holder (0 for none) into `wleaf[w].w`.
kernel void ty_binder_fin(
    device const uint2* lreq [[buffer(0)]],
    device const uint* lres  [[buffer(1)]],
    device uint4* wleaf      [[buffer(2)]],
    constant uint& nw        [[buffer(3)]],
    uint w [[thread_position_in_grid]]
) {
    if (w >= nw) return;
    if (lreq[w].y != NO_REQ) wleaf[w].w = lres[w];
}
