// Associated item lookup for type-relative paths (`T::Item`, `Self::Output`, `<T as Tr>::X` where `X` comes from a
// supertrait) and for assoc type bindings: bounds in scope, supertrait search, all from resolver tables only.

struct NameTab {
    device const ulong* ekey;
    device const uint* eval;
    device const uint2* seg;
    device const uint4* d1;
    device const uint4* d0;
    uint sb;  // symbol bits of the name table keys
    thread TyFuel* fu;  // the thread's fuel (fuel.metal)
};

// The assoc type named `name` of trait `tdef`, or NONE.
TY_INLINE uint lookup_assoc_ty(thread const NameTab& t, uint tdef, uint name) {
    uint c = t.d1[tdef].y;
    if (c == NONE) return NONE;
    ulong key = (ulong(c) << (t.sb + 2u)) | (ulong(NS_TYPE) << t.sb) | ulong(name);
    uint2 sg = t.seg[c];
    uint lo = sg.x, hi = sg.y, f = 0u;
    while (lo < hi) {
        FUEL_STEP(t.fu, f, ASSOC_BIN);
        uint mid = (lo + hi) >> 1;
        if (t.ekey[mid] < key) lo = mid + 1u; else hi = mid;
    }
    if (lo >= sg.y || t.ekey[lo] != key) return NONE;
    uint r = t.eval[lo];
    if (res_class(r) != RC_DEF) return NONE;
    uint d = res_payload(r);
    return ((t.d0[d].y & 0xFFu) == DK_ASSOC_TY) ? d : NONE;
}

// The trait a bound names (its path is a header path with a DEF resolution), or NONE.
TY_INLINE uint bound_trait(
    device const uint* ppos, device const uint* pres, device const uint* pflags, thread const NameTab& t, uint b
) {
    uint p = ppos[b];
    if (p == NONE || (pflags[p] & PF_REST_MASK) != 0u) return NONE;
    uint r = pres[p];
    if (res_class(r) != RC_DEF) return NONE;
    uint d = res_payload(r);
    uint k = t.d0[d].y & 0xFFu;
    return (k == DK_TRAIT || k == DK_TRAIT_ALIAS) ? d : NONE;
}

// Cursor over the supertrait bound nodes of a trait: its direct bounds, then the bounds of `where Self: ..` clauses.
struct SuperIter {
    uint c;
    uint end;
    uint w;
    uint wend;
    uint x;
    uint xend;
};

TY_INLINE SuperIter super_iter(device const uint* size, uint trait_node) {
    SuperIter it = {trait_node + 1u, trait_node + size[trait_node], 0u, 0u, 0u, 0u};
    return it;
}

// The next supertrait bound node of a trait, or NONE when exhausted (or out of fuel).
TY_INLINE uint next_super_bound(
    device const uint* head, device const uint* size, device const uint* ppos, device const uint* pres,
    thread SuperIter& it, thread TyFuel* fu
) {
    for (uint fc = 0u;;) {
        FUEL_STEP(fu, fc, SUPER_KIDS);
        if (it.x < it.xend) {
            uint fx = 0u;
            while (it.x < it.xend) {
                FUEL_STEP(fu, fx, SUPER_WHERE_BOUND);
                uint cur = it.x;
                it.x += size[cur];
                if (kind_of(head[cur]) == K_TRAIT_BOUND) return cur;
            }
            if (it.x < it.xend) return NONE;
        }
        if (it.w < it.wend) {
            uint fw = 0u;
            while (it.w < it.wend) {
                FUEL_STEP(fu, fw, SUPER_WHERE);
                uint cur_w = it.w;
                uint w_end = cur_w + size[cur_w];
                it.w = w_end;
                if (kind_of(head[cur_w]) == K_WHERE_TYPE) {
                    uint bt = NONE, y = cur_w + 1u, fy = 0u;
                    while (y < w_end && bt == NONE) {
                        FUEL_STEP(fu, fy, SUPER_WHERE_TY);
                        if (is_ty_kind(kind_of(head[y]))) bt = y;
                        y += size[y];
                    }
                    if (bt == NONE && y < w_end) return NONE;
                    uint p = (bt == NONE) ? NONE : ppos[bt];
                    if (p != NONE && res_class(pres[p]) == RC_SELF_TY_PARAM) {
                        it.x = cur_w + 1u;
                        it.xend = w_end;
                        break;
                    }
                }
            }
            if (it.x < it.xend) continue;
            if (it.w < it.wend) return NONE;
        }
        if (it.c >= it.end) return NONE;
        uint cur_c = it.c;
        uint c_end = cur_c + size[cur_c];
        it.c = c_end;
        uint ck = kind_of(head[cur_c]);
        if (ck == K_TRAIT_BOUND) return cur_c;
        if (ck == K_WHERE) {
            it.w = cur_c + 1u;
            it.wend = c_end;
        }
    }
    return NONE;
}

// Out-of-line read-only table view (no `thread` pointer) and return structs (by-value `TyFuel`: docs/GPU-SAFETY.md).
#define MAX_ASSOC_HOPS 8u

struct NameTabVal {
    device const ulong* ekey;
    device const uint* eval;
    device const uint2* seg;
    device const uint4* d1;
    device const uint4* d0;
    uint sb;
};

struct AssocF {
    uint item;
    uint hops[MAX_ASSOC_HOPS];
    uint nh;
    TyFuel tf;
};

struct ParamBoundF {
    uint bound;
    uint item;
    uint hops[MAX_ASSOC_HOPS];
    uint nh;
    TyFuel tf;
};

// Finds the assoc type `name` in trait `t0` or its supertraits (depth <= MAX_ASSOC_HOPS). Fills `hops` with the
// supertrait bound nodes on the way (their trait refs, lowered with `Self`, give each step's arguments) and returns
// the item. Tracks visited traits by best depth to prevent exponential blowup on diamond hierarchies (e.g. petgraph).
__attribute__((noinline)) AssocF find_assoc_ool(
    device const uint* head, device const uint* size, device const uint* ppos, device const uint* pres,
    device const uint* pflags, thread const NameTabVal& tv, uint t0, uint name, TyFuel tf
) {
    AssocF r;
    r.item = NONE;
    for (uint i = 0u; i < MAX_ASSOC_HOPS; i++) r.hops[i] = 0u;  // fuel: bounded (MAX_ASSOC_HOPS)
    r.nh = 0u;
    r.tf = tf;
    NameTab t = {tv.ekey, tv.eval, tv.seg, tv.d1, tv.d0, tv.sb, &r.tf};
    uint a = lookup_assoc_ty(t, t0, name);
    if (a != NONE) { r.item = a; return r; }
    uint hops[MAX_ASSOC_HOPS];
    SuperIter it[MAX_ASSOC_HOPS];
    uint path_tr[MAX_ASSOC_HOPS];
    uint seen_tr[16];
    uint seen_d[16];
    uint n_seen = 0u;
    uint depth = 0u;
    path_tr[0] = t0;
    it[0] = super_iter(size, t.d0[t0].x);
    for (uint f = 0u;;) {
        FUEL_STEP(&r.tf, f, ASSOC_SEARCH);
        SuperIter cur = it[depth];
        uint b = next_super_bound(head, size, ppos, pres, cur, &r.tf);
        it[depth] = cur;
        if (b == NONE) {
            if (depth == 0u) return r;
            depth--;
            continue;
        }
        uint t1 = bound_trait(ppos, pres, pflags, t, b);
        if (t1 == NONE) continue;
        bool on_path = false;
        for (uint k = 0u; k <= depth; k++) {  // fuel: bounded (depth < MAX_ASSOC_HOPS)
            if (path_tr[k] == t1) { on_path = true; break; }
        }
        if (on_path) continue;
        hops[depth] = b;
        a = lookup_assoc_ty(t, t1, name);
        if (a != NONE) {
            r.item = a;
            r.nh = depth + 1u;
            for (uint i = 0u; i < r.nh; i++) r.hops[i] = hops[i];  // fuel: bounded (nh <= MAX_ASSOC_HOPS)
            return r;
        }
        if (depth + 1u < MAX_ASSOC_HOPS) {
            bool skip = false;
            bool found_seen = false;
            for (uint k = 0u; k < n_seen; k++) {  // fuel: bounded (n_seen <= 16)
                if (seen_tr[k] == t1) {
                    found_seen = true;
                    if (depth >= seen_d[k]) skip = true;
                    else seen_d[k] = depth;
                    break;
                }
            }
            if (skip) continue;
            if (!found_seen && n_seen < 16u) {
                seen_tr[n_seen] = t1;
                seen_d[n_seen] = depth;
                n_seen++;
            }
            depth++;
            path_tr[depth] = t1;
            it[depth] = super_iter(size, t.d0[t1].x);
        }
    }
    return r;
}

TY_INLINE uint find_assoc(
    device const uint* head, device const uint* size, device const uint* ppos, device const uint* pres,
    device const uint* pflags, thread const NameTab& t, uint t0, uint name, thread uint* hops, thread uint& nh
) {
    NameTabVal tv = {t.ekey, t.eval, t.seg, t.d1, t.d0, t.sb};
    AssocF r = find_assoc_ool(head, size, ppos, pres, pflags, tv, t0, name, *t.fu);
    *t.fu = r.tf;
    nh = r.nh;
    for (uint i = 0u; i < r.nh; i++) hops[i] = r.hops[i];  // fuel: bounded (nh <= MAX_ASSOC_HOPS)
    return r.item;
}

// The first bound in scope of a type parameter (`target_cls == RC_DEF`, `target == pnode`) or `Self`
// (`target_cls == RC_SELF_TY_PARAM`, or `target_cls == RC_SELF_TY_ALIAS` with `target == impl_def`) that provides
// `name`: the parameter's own bounds (for `RC_DEF`), then `where ...: ..` clauses of the enclosing owner and of its
// parent owner. Returns the bound node.
__attribute__((noinline)) ParamBoundF find_param_bound_ool(
    device const uint* head, device const uint* parent, device const uint* size, device const uint* ppos,
    device const uint* pres, device const uint* pflags, thread const NameTabVal& tv, uint at_node, uint target_cls,
    uint target, uint name, TyFuel tf
) {
    ParamBoundF r;
    r.bound = NONE;
    r.item = NONE;
    for (uint i = 0u; i < MAX_ASSOC_HOPS; i++) r.hops[i] = 0u;  // fuel: bounded (MAX_ASSOC_HOPS)
    r.nh = 0u;
    r.tf = tf;
    NameTab t = {tv.ekey, tv.eval, tv.seg, tv.d1, tv.d0, tv.sb, &r.tf};
    uint hops[MAX_ASSOC_HOPS];
    uint nh = 0u;
    // The parameter's own bounds.
    if (target_cls == RC_DEF) {
        uint c = target + 1u, end = target + size[target], f = 0u;
        while (c < end) {
            FUEL_STEP(&r.tf, f, PB_KIDS);
            if (kind_of(head[c]) == K_TRAIT_BOUND) {
                uint tr = bound_trait(ppos, pres, pflags, t, c);
                if (tr != NONE) {
                    uint item = find_assoc(head, size, ppos, pres, pflags, t, tr, name, hops, nh);
                    if (item != NONE) {
                        r.bound = c; r.item = item; r.nh = nh;
                        for (uint i = 0u; i < nh; i++) r.hops[i] = hops[i];  // fuel: bounded (nh <= MAX_ASSOC_HOPS)
                        return r;
                    }
                }
            }
            c += size[c];
        }
    }
    // Where clauses of the enclosing owners.
    uint owner = enclosing_owner(head, parent, at_node, &r.tf);
    for (uint level = 0u; level < 2u && owner != NONE; level++) {  // fuel: bounded
        uint wc = find_child(head, size, owner, K_WHERE, &r.tf);
        if (wc != NONE) {
            uint w = wc + 1u, wend = wc + size[wc], fw = 0u;
            while (w < wend) {
                FUEL_STEP(&r.tf, fw, PB_WHERE);
                if (kind_of(head[w]) == K_WHERE_TYPE) {
                    uint bt = NONE, x = w + 1u, xend = w + size[w], fx = 0u;
                    while (x < xend && bt == NONE) {
                        FUEL_STEP(&r.tf, fx, PB_WHERE_TY);
                        if (is_ty_kind(kind_of(head[x]))) bt = x;
                        x += size[x];
                    }
                    uint p = (bt == NONE) ? NONE : ppos[bt];
                    bool match = false;
                    if (p != NONE && (pflags[p] & PF_REST_MASK) == 0u) {
                        uint rv = pres[p];
                        if (target_cls == RC_DEF) {
                            match = res_class(rv) == RC_DEF && t.d0[res_payload(rv)].x == target;
                        } else if (target_cls == RC_SELF_TY_PARAM) {
                            match = res_class(rv) == RC_SELF_TY_PARAM;
                        } else if (target_cls == RC_SELF_TY_ALIAS) {
                            match = res_class(rv) == RC_SELF_TY_ALIAS && res_payload(rv) == target;
                        }
                    }
                    if (match) {
                        x = w + 1u;
                        fx = 0u;
                        while (x < xend) {
                            FUEL_STEP(&r.tf, fx, PB_WHERE_BOUND);
                            if (kind_of(head[x]) == K_TRAIT_BOUND) {
                                uint tr = bound_trait(ppos, pres, pflags, t, x);
                                if (tr != NONE) {
                                    uint item = find_assoc(head, size, ppos, pres, pflags, t, tr, name, hops, nh);
                                    if (item != NONE) {
                                        r.bound = x; r.item = item; r.nh = nh;
                                        for (uint i = 0u; i < nh; i++) r.hops[i] = hops[i];  // fuel: bounded (nh <= MAX_ASSOC_HOPS)
                                        return r;
                                    }
                                }
                            }
                            x += size[x];
                        }
                    }
                }
                w += size[w];
            }
        }
        owner = parent_owner(head, parent, owner);
    }
    return r;
}

TY_INLINE uint find_param_bound(
    device const uint* head, device const uint* parent, device const uint* size, device const uint* ppos,
    device const uint* pres, device const uint* pflags, thread const NameTab& t, uint at_node, uint target_cls,
    uint target, uint name, thread uint* hops, thread uint& nh, thread uint& item
) {
    NameTabVal tv = {t.ekey, t.eval, t.seg, t.d1, t.d0, t.sb};
    ParamBoundF r = find_param_bound_ool(head, parent, size, ppos, pres, pflags, tv, at_node, target_cls, target, name, *t.fu);
    *t.fu = r.tf;
    item = r.item;
    nh = r.nh;
    for (uint i = 0u; i < r.nh; i++) hops[i] = r.hops[i];  // fuel: bounded (nh <= MAX_ASSOC_HOPS)
    return r.bound;
}

// Flags of a list element: a type id, or a tagged const.
TY_INLINE uint elem_flags(device const uint4* ents, device const uint* pool, uint e) {
    if (e == UNSET) return 0u;
    if ((e & CONST_TAG) != 0u) {
        uint c = e & ~CONST_TAG;
        uint ck = pool[c];
        if (ck == CK_PARAM) return TF_HAS_PARAM;
        if (ck == CK_UNEVAL) return (pool[c + 2u] != 0u && pool[c + 2u] != UNSET) ? TF_HAS_PARAM : 0u;
        if (ck == CK_ERROR) return TF_HAS_ERROR | (pool[c + 1u] != 0u ? TF_HAS_UNSUPPORTED : 0u);
        return 0u;
    }
    return ents[e].w;
}

// The parameter index a hop's argument `e` names (`Self` is 0; a supertrait bound's arguments speak of the sub-trait's
// parameters), NONE for any other type or const (CPU twin `shorthand::hop_param`).
TY_INLINE uint hop_param(device const uint4* ents, device const uint* pool, uint e) {
    if ((e & CONST_TAG) != 0u) {
        uint c = e & ~CONST_TAG;
        return pool[c] == CK_PARAM ? pool[c + 1u] : NONE;
    }
    uint4 t = ents[e];
    return t.x == TK_PARAM ? t.y : NONE;
}

// What a hop's argument `e` that names no parameter is: itself, or the shorthand error when a parameter is inside.
TY_INLINE uint hop_other(device const uint4* ents, uint e) {
    return ((e & CONST_TAG) == 0u && (ents[e].w & TF_HAS_PARAM) != 0u) ? TY_ERR0 + ERR_ASSOC_SHORTHAND : e;
}

// The row a shorthand path's W node needs past `ROW_SLACK` over its `nk` kids (kid entries nobody reads make it): the
// trait ref of the item's trait and the item's own arguments (`Self::Name` in a trait of 9 parameters has no kid for
// the trait's identity list). CPU twin `shorthand::row_pad`.
TY_INLINE uint shorthand_pad(device const uint4* d0, device const uint4* ginfo, uint4 info, uint nk) {
    if ((info.x >> 28) == 0u || info.z != 0u || info.y == NONE) return 0u;
    uint tr = d0[info.y].w;
    if (tr == NONE) return 0u;
    uint need = ginfo[d0[tr].x].x + ((info.x >> 16) & 0xFFFu);
    return need > nk + ROW_SLACK ? need - nk - ROW_SLACK : 0u;
}

