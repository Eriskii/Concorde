// Predicates (`predicates_of`): one row per clause, from the bounds and parameters of every item.
//
// Sources, in arena order: every TRAIT_BOUND in a parameter's bounds, a where clause, a trait's supertraits or an
// associated type's bounds; every type and const parameter (implicit `Sized`, const parameter types); every trait
// (implicit `Self: MetaSized`) and every associated type of a trait (implicit `Proj: Sized`). Each source writes a
// variable number of rows (measure, scan, emit), so row order depends only on the arena.
//
// Row: r0 = (owner node, kind | tags << 8 | flags << 16, a, b), r1 = (source node, 0, 0, 0).
//   PK_TRAIT: a = trait ref list `[Self, args..]` (0 = error), b = trait def; flag 1 negative.
//   PK_PROJ:  a = the projection type (patched after interning), b = the term (type or tagged const).
//   PK_CONST: a = const parameter (tagged const), b = its type.        PK_HOST: like PK_TRAIT (`[const]` bound).
// tags: 1 `pred` (explicit clauses of the owner), 2 `super` (supertrait clause), 4 `bound` (item bound of an assoc ty).

#define PK_TRAIT 1u
#define PK_PROJ 2u
#define PK_CONST 3u
#define PK_HOST 4u

struct Rows {
    device uint4* r0;
    device uint4* r1;
    device uint2* lreq;
    device uint* lsc;
    device uint4* treq;
    uint at;
    uint n;
    bool emit;
    uint cap;
    device atomic_uint* status;
};

struct PCtx {
    device const uint* head;
    device const uint* parent;
    device const uint* size;
    device const uint* payload;
    device const uint* wpos;
    device const uint* ppos;
    device const uint* pres;
    device const uint* pflags;
    NameTab nt;
    device const uint* out;
    device const uint* pool;
    device const uint4* ents;
    device const uint* wk;
    device const uint* lang;  // [sized, meta_sized, pointee_sized] DefIds
    device const uint* pout;
    device const uint* gident;
    device const uint* dof;
};

TY_INLINE void put_row(thread Rows& r, uint owner, uint kind, uint tags, uint flags, uint a, uint b, uint src) {
    uint i = r.at + r.n;
    if (r.emit && i < r.cap) {
        r.r0[i] = uint4(owner, kind | (tags << 8) | (flags << 16), a, b);
        r.r1[i] = uint4(src, 0u, 0u, 0u);
        r.lreq[i] = uint2(0u, NO_REQ);
        r.treq[i] = uint4(0u, 0u, 0u, 0u);
    }
    r.n++;
}

TY_INLINE uint w_out(thread const PCtx& c, uint node) {
    uint w = (node == NONE) ? NONE : c.wpos[node];
    return w == NONE ? 0u : c.out[w];
}

TY_INLINE bool is_sizedness(thread const PCtx& c, uint t) {
    return t != NONE && (t == c.lang[0] || t == c.lang[1] || t == c.lang[2]);
}

// Out-of-line read-only context (no `thread` pointer) and return struct (by-value `TyFuel`: docs/GPU-SAFETY.md).
struct SizedCtx {
    device const uint* head;
    device const uint* size;
    device const uint* ppos;
    device const uint* pres;
    device const uint* pflags;
    NameTabVal tv;
    device const uint* lang;
};

struct PredU32F {
    uint v;
    TyFuel tf;
};

TY_INLINE bool is_sizedness_lang(device const uint* lang, uint t) {
    return t != NONE && (t == lang[0] || t == lang[1] || t == lang[2]);
}

// 0 = no sizedness bound, 1 = only `?Sized`, 2 = an explicit `Sized` / `MetaSized` / `PointeeSized` bound.
__attribute__((noinline)) PredU32F sizedness_of_bounds_ool(
    thread const SizedCtx& sc, uint first_bound_parent, uint where_owner, uint pdef_node, TyFuel tf
) {
    PredU32F r = {0u, tf};
    NameTab nt = {sc.tv.ekey, sc.tv.eval, sc.tv.seg, sc.tv.d1, sc.tv.d0, sc.tv.sb, &r.tf};
    bool relaxed = false, explicit_ = false;
    if (first_bound_parent != NONE) {
        uint ch = first_bound_parent + 1u, end = first_bound_parent + sc.size[first_bound_parent], f = 0u;
        while (ch < end) {
            FUEL_STEP(&r.tf, f, SZ_BOUNDS);
            if (kind_of(sc.head[ch]) == K_TRAIT_BOUND) {
                uint t = bound_trait(sc.ppos, sc.pres, sc.pflags, nt, ch);
                if (is_sizedness_lang(sc.lang, t)) {
                    if ((flags_of(sc.head[ch]) & A_F_MAYBE) != 0u) relaxed = true; else explicit_ = true;
                }
            }
            ch += sc.size[ch];
        }
    }
    uint wc = (where_owner == NONE) ? NONE : find_child(sc.head, sc.size, where_owner, K_WHERE, &r.tf);
    if (wc != NONE && pdef_node != NONE) {
        uint w = wc + 1u, wend = wc + sc.size[wc], fw = 0u;
        while (w < wend) {
            FUEL_STEP(&r.tf, fw, SZ_WHERE);
            if (kind_of(sc.head[w]) == K_WHERE_TYPE) {
                uint bt = NONE, x = w + 1u, xend = w + sc.size[w], fx = 0u;
                while (x < xend && bt == NONE) {
                    FUEL_STEP(&r.tf, fx, SZ_WHERE_TY);
                    if (is_ty_kind(kind_of(sc.head[x]))) bt = x;
                    x += sc.size[x];
                }
                uint p = (bt == NONE) ? NONE : sc.ppos[bt];
                bool mine = p != NONE && (sc.pflags[p] & PF_REST_MASK) == 0u && res_class(sc.pres[p]) == RC_DEF &&
                            nt.d0[res_payload(sc.pres[p])].x == pdef_node;
                if (mine) {
                    x = w + 1u;
                    fx = 0u;
                    while (x < xend) {
                        FUEL_STEP(&r.tf, fx, SZ_WHERE_BOUND);
                        if (kind_of(sc.head[x]) == K_TRAIT_BOUND) {
                            uint t = bound_trait(sc.ppos, sc.pres, sc.pflags, nt, x);
                            if (is_sizedness_lang(sc.lang, t)) {
                                if ((flags_of(sc.head[x]) & A_F_MAYBE) != 0u) relaxed = true; else explicit_ = true;
                            }
                        }
                        x += sc.size[x];
                    }
                }
            }
            w += sc.size[w];
        }
    }
    r.v = explicit_ ? 2u : (relaxed ? 1u : 0u);
    return r;
}

TY_INLINE uint sizedness_of_bounds(thread const PCtx& c, uint first_bound_parent, uint where_owner, uint pdef_node) {
    SizedCtx sc = {c.head, c.size, c.ppos, c.pres, c.pflags,
                   {c.nt.ekey, c.nt.eval, c.nt.seg, c.nt.d1, c.nt.d0, c.nt.sb}, c.lang};
    PredU32F r = sizedness_of_bounds_ool(sc, first_bound_parent, where_owner, pdef_node, *c.nt.fu);
    *c.nt.fu = r.tf;
    return r.v;
}

// Sizedness among a trait's supertrait bounds (including `where Self: ..`).
__attribute__((noinline)) PredU32F trait_self_sizedness_ool(thread const SizedCtx& sc, uint trait_node, TyFuel tf) {
    PredU32F r = {0u, tf};
    NameTab nt = {sc.tv.ekey, sc.tv.eval, sc.tv.seg, sc.tv.d1, sc.tv.d0, sc.tv.sb, &r.tf};
    bool relaxed = false, explicit_ = false;
    SuperIter it = super_iter(sc.size, trait_node);
    for (uint f = 0u;;) {
        FUEL_STEP(&r.tf, f, SUPERS);
        uint b = next_super_bound(sc.head, sc.size, sc.ppos, sc.pres, it, &r.tf);
        if (b == NONE) break;
        uint t = bound_trait(sc.ppos, sc.pres, sc.pflags, nt, b);
        if (is_sizedness_lang(sc.lang, t)) {
            if ((flags_of(sc.head[b]) & A_F_MAYBE) != 0u) relaxed = true; else explicit_ = true;
        }
    }
    r.v = explicit_ ? 2u : (relaxed ? 1u : 0u);
    return r;
}

TY_INLINE uint trait_self_sizedness(thread const PCtx& c, uint trait_node) {
    SizedCtx sc = {c.head, c.size, c.ppos, c.pres, c.pflags,
                   {c.nt.ekey, c.nt.eval, c.nt.seg, c.nt.d1, c.nt.d0, c.nt.sb}, c.lang};
    PredU32F r = trait_self_sizedness_ool(sc, trait_node, *c.nt.fu);
    *c.nt.fu = r.tf;
    return r.v;
}

// The projection `<.. as Trait>::name`: the list `[Self, args..]` of the trait that owns `name`, from the bound's own
// trait ref `bound_list` and the supertrait hops. Writes the list into the row's `lsc` slot and a type request. The
// arguments are read where they are, each by a walk back through the hops (`shorthand.rs`, the CPU twin); a list wider
// than a row's slot (`LK`) sets status bit 4096 in the count pass (the stage fails) instead of losing the rest.
TY_INLINE bool put_projection(
    thread const PCtx& c, thread Rows& r, uint owner, uint tags, uint bound_node, uint tdef, uint bound_list,
    uint name, uint term
) {
    uint hops[3];
    uint nh = 0u;
    uint item = find_assoc(c.head, c.size, c.ppos, c.pres, c.pflags, c.nt, tdef, name, hops, nh);
    uint i = r.at + r.n;
    uint hl[3] = {0u, 0u, 0u};
    uint n0 = 0u, nfin = 0u;
    bool bad = (item == NONE || bound_list == 0u || bound_list == UNSET);
    if (!bad) {
        n0 = c.pool[bound_list - 1u];
        nfin = n0;
        for (uint hop = 0u; hop < nh && !bad; hop++) {  // fuel: bounded (nh <= 3)
            uint l = w_out(c, hops[hop]);
            if (l == 0u || l == UNSET) { bad = true; break; }
            hl[hop] = l;
            nfin = c.pool[l - 1u];
        }
        if (!bad && nfin > LK) {
            // (The count pass reports it; both passes give the row the error.)
            if (r.status != nullptr) atomic_fetch_or_explicit(&r.status[0], 4096u, memory_order_relaxed);
            bad = true;
        }
    }
    put_row(r, owner, PK_PROJ, tags, 0u, bad ? (TY_ERR0 + ERR_ASSOC_SHORTHAND) : 0u, term, bound_node);
    if (r.emit && !bad && i < r.cap) {
        uint af = 0u;
        for (uint k = 0u, f = 0u; k < nfin; k++) {
            FUEL_STEP(c.nt.fu, f, PRED_PROJ_ARGS);
            // Back through the hops to the argument of the bound's ref that argument `k` is, or what a hop writes there.
            uint idx = k, v = NONE;
            for (uint h = nh; h > 0u; h--) {  // fuel: bounded (nh <= 3)
                if (idx == 0u) continue;
                uint nb = (h == 1u) ? n0 : c.pool[hl[h - 2u] - 1u];
                uint a = c.pool[hl[h - 1u] + idx];
                uint p = hop_param(c.ents, c.pool, a);
                if (p == NONE) { v = hop_other(c.ents, a); break; }
                if (p >= nb) { v = TY_ERROR; break; }
                idx = p;
            }
            if (v == NONE) v = c.pool[bound_list + idx];
            r.lsc[i * LK + k] = v;
            af |= elem_flags(c.ents, c.pool, v);
        }
        r.lreq[i] = uint2(i * LK, nfin);
        r.treq[i] = uint4(TK_ALIAS_PROJ, item, 0u, af | TF_HAS_PROJ);
    }
    return true;
}

// Rows of one source node.
TY_INLINE void pred_rows(thread const PCtx& c, uint s, thread Rows& r) {
    uint k = kind_of(c.head[s]);
    if (k == K_TRAIT_BOUND) {
        uint par = c.parent[s];
        uint pk = kind_of(c.head[par]);
        uint owner = NONE, tags = 1u;
        if (pk == K_TYPE_PARAM) { owner = c.parent[c.parent[par]]; }
        else if (pk == K_WHERE_TYPE) {
            owner = c.parent[c.parent[par]];
            if (kind_of(c.head[owner]) == K_TRAIT) {
                // `where Self: Bound` on a trait is a supertrait clause too.
                uint bt = NONE, x = par + 1u, xend = par + c.size[par], f = 0u;
                while (x < xend && bt == NONE) {
                    FUEL_STEP(c.nt.fu, f, PRED_WHERE_SELF);
                    if (is_ty_kind(kind_of(c.head[x]))) bt = x;
                    x += c.size[x];
                }
                uint pp = (bt == NONE) ? NONE : c.ppos[bt];
                if (pp != NONE && res_class(c.pres[pp]) == RC_SELF_TY_PARAM) tags = 3u;
            }
        }
        else if (pk == K_TRAIT) { owner = par; tags = 3u; }
        else if (pk == K_TYPE_ALIAS) { owner = par; tags = 4u; }
        else return;
        uint tdef = bound_trait(c.ppos, c.pres, c.pflags, c.nt, s);
        if (tdef == NONE) return;
        uint fl = flags_of(c.head[s]);
        if ((fl & A_F_MAYBE) != 0u || tdef == c.lang[2]) return;
        uint list = w_out(c, s);
        put_row(r, owner, PK_TRAIT, tags, (fl & A_F_BOUND_NEG) != 0u ? 1u : 0u, list, tdef, s);
        uint seg = last_child(c.head, c.size, s, c.nt.fu);
        if (seg == NONE || kind_of(c.head[seg]) != K_PATH_SEG) return;
        if ((flags_of(c.head[seg]) & A_F_PAREN_ARGS) != 0u) {
            // `Fn(A) -> R`: `<Self as FnOnce<(A,)>>::Output == R`.
            uint ret = ((flags_of(c.head[seg]) & A_F_HAS_RET) != 0u) ? last_child(c.head, c.size, seg, c.nt.fu) : NONE;
            uint term = (ret == NONE) ? TY_UNIT : w_out(c, ret);
            put_projection(c, r, owner, tags, s, tdef, list, c.wk[32], term);
            return;
        }
        uint a = seg + 1u, aend = seg + c.size[seg], fa = 0u;
        while (a < aend) {
            FUEL_STEP(c.nt.fu, fa, PRED_ARGS);
            if (kind_of(c.head[a]) == K_ASSOC_BINDING && (flags_of(c.head[a]) & A_F_ASSOC_BOUND) == 0u) {
                uint term = TY_ERROR;
                uint x = a + 1u, xend = a + c.size[a], fx = 0u;
                while (x < xend) {
                    FUEL_STEP(c.nt.fu, fx, PRED_TERM);
                    uint xk = kind_of(c.head[x]);
                    if (is_ty_kind(xk) || xk == K_CONST_ARG) { term = w_out(c, x); break; }
                    x += c.size[x];
                }
                put_projection(c, r, owner, tags, s, tdef, list, c.payload[a], term);
            }
            a += c.size[a];
        }
        return;
    }
    if (k == K_TYPE_PARAM || k == K_CONST_PARAM) {
        uint g = c.parent[s];
        uint owner = (g == NONE) ? NONE : c.parent[g];
        if (owner == NONE || !is_owner_kind(kind_of(c.head[owner]))) return;
        if (k == K_CONST_PARAM) {
            uint ty = NONE, x = s + 1u, xend = s + c.size[s], f = 0u;
            while (x < xend && ty == NONE) {
                FUEL_STEP(c.nt.fu, f, PRED_CONST_TY);
                if (is_ty_kind(kind_of(c.head[x]))) ty = x;
                x += c.size[x];
            }
            put_row(r, owner, PK_CONST, 1u, 0u, c.pout[s], w_out(c, ty), s);
            return;
        }
        uint sz = sizedness_of_bounds(c, s, owner, s);
        if (sz == 2u) return;
        put_row(r, owner, PK_TRAIT, 1u, 0u, 0u, c.lang[sz == 1u ? 1 : 0], s);
        if (r.emit && r.at + r.n - 1u < r.cap) {
            // The list is `[param type]`: written by the fixup kernel (it needs an interning round).
            uint i = r.at + r.n - 1u;
            r.lsc[i * LK] = c.pout[s];
            r.lreq[i] = uint2(i * LK, 1u);
        }
        return;
    }
    if (k == K_TRAIT) {
        uint sz = trait_self_sizedness(c, s);
        if (sz == 2u) return;
        put_row(r, s, PK_TRAIT, 3u, 0u, 0u, c.lang[1], s);
        if (r.emit && r.at + r.n - 1u < r.cap) {
            uint i = r.at + r.n - 1u;
            r.lsc[i * LK] = TY_SELF_PARAM;
            r.lreq[i] = uint2(i * LK, 1u);
        }
        return;
    }
    if (k == K_TYPE_ALIAS) {
        uint sz = sizedness_of_bounds(c, s, NONE, NONE);
        if (sz == 2u) return;
        uint self_ty = w_out(c, s);
        put_row(r, s, PK_TRAIT, 4u, 0u, 0u, c.lang[sz == 1u ? 1 : 0], s);
        if (r.emit && r.at + r.n - 1u < r.cap) {
            uint i = r.at + r.n - 1u;
            r.lsc[i * LK] = self_ty;
            r.lreq[i] = uint2(i * LK, 1u);
        }
    }
}

// A source node of the predicate stage: bounds in bound positions, parameters of owners, traits, assoc types of traits.
kernel void ty_pred_flag(
    device const uint* head   [[buffer(0)]],
    device const uint* parent [[buffer(1)]],
    device const uint* size   [[buffer(2)]],
    device const uint* dead   [[buffer(3)]],
    device uint* flag         [[buffer(4)]],
    constant PrepParams& p    [[buffer(5)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n_nodes) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_pred_flag, TY_CAP_ty_pred_flag);
    thread TyFuel* fu = &tf;
    uint k = kind_of(head[i]);
    bool src = false;
    if (k == K_TRAIT_BOUND) {
        uint pk = kind_of(head[parent[i]]);
        src = pk == K_TYPE_PARAM || pk == K_WHERE_TYPE || pk == K_TRAIT || pk == K_TYPE_ALIAS;
    } else if (k == K_TYPE_PARAM || k == K_CONST_PARAM || k == K_TRAIT) {
        src = true;
    } else if (k == K_TYPE_ALIAS) {
        uint il = parent[i];
        uint tr = (il == NONE || kind_of(head[il]) != K_ITEM_LIST) ? NONE : parent[il];
        src = tr != NONE && kind_of(head[tr]) == K_TRAIT;
    }
    flag[i] = (src && node_alive(dead, parent, i, p.has_dead, fu)) ? 1u : 0u;
}

#define PRED_BINDINGS \
    device const uint* head [[buffer(0)]], device const uint* parent [[buffer(1)]], \
    device const uint* size [[buffer(2)]], device const uint* payload [[buffer(3)]], \
    device const uint* wpos [[buffer(4)]], device const uint* ppos [[buffer(5)]], \
    device const uint* pres [[buffer(6)]], device const uint* pflags [[buffer(7)]], \
    device const ulong* ekey [[buffer(8)]], device const uint* eval [[buffer(9)]], \
    device const uint2* seg [[buffer(10)]], device const uint4* d1 [[buffer(11)]], \
    device const uint4* d0 [[buffer(12)]], constant uint2& sbc [[buffer(13)]], \
    device const uint* out [[buffer(14)]], device const uint* pool [[buffer(15)]], \
    device const uint4* ents [[buffer(16)]], device const uint* wk [[buffer(17)]], \
    device const uint* lang [[buffer(18)]], device const uint* pout [[buffer(19)]], \
    device const uint* gident [[buffer(20)]], device const uint* dof [[buffer(21)]], \
    device const uint* slist [[buffer(22)]], device atomic_uint* fu_buf [[buffer(30)]]

kernel void ty_pred_count(
    PRED_BINDINGS,
    device uint* pcount [[buffer(23)]],
    constant uint& n    [[buffer(24)]],
    device atomic_uint* status [[buffer(25)]],
    uint q [[thread_position_in_grid]]
) {
    if (q >= n) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_pred_count, TY_CAP_ty_pred_count);
    thread TyFuel* fu = &tf;
    PCtx c = {head, parent, size, payload, wpos, ppos, pres, pflags, {ekey, eval, seg, d1, d0, sbc.x, fu}, out, pool, ents, wk,
              lang, pout, gident, dof};
    Rows r = {nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u, false, 0u, status};
    pred_rows(c, slist[q], r);
    pcount[q] = r.n;
}

kernel void ty_pred_emit(
    PRED_BINDINGS,
    device const uint* poff [[buffer(23)]],
    device uint4* r0        [[buffer(24)]],
    device uint4* r1        [[buffer(25)]],
    device uint2* lreq      [[buffer(26)]],
    device uint* lsc        [[buffer(27)]],
    device uint4* treq      [[buffer(28)]],
    constant uint& n        [[buffer(29)]],
    uint q [[thread_position_in_grid]]
) {
    if (q >= n) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_pred_emit, TY_CAP_ty_pred_emit);
    thread TyFuel* fu = &tf;
    PCtx c = {head, parent, size, payload, wpos, ppos, pres, pflags, {ekey, eval, seg, d1, d0, sbc.x, fu}, out, pool, ents, wk,
              lang, pout, gident, dof};
    Rows r = {r0, r1, lreq, lsc, treq, poff[q], 0u, true, sbc.y, nullptr};
    pred_rows(c, slist[q], r);
}

// After the list round: the projection rows take their list id into the type request.
kernel void ty_pred_patch(
    device const uint4* r0   [[buffer(0)]],
    device const uint* lres  [[buffer(1)]],
    device uint4* treq       [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    if ((r0[i].y & 0xFFu) == PK_PROJ && treq[i].x != 0u) treq[i].z = lres[i];
}

// After the type round: projection rows get their alias type; one-element lists become the trait ref `[Self]`.
kernel void ty_pred_fin(
    device uint4* r0         [[buffer(0)]],
    device const uint* tres  [[buffer(1)]],
    device const uint* lres  [[buffer(2)]],
    device const uint2* lreq [[buffer(3)]],
    constant uint& n         [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint kind = r0[i].y & 0xFFu;
    if (kind == PK_PROJ && tres[i] != 0u) r0[i].z = tres[i];
    else if (kind == PK_TRAIT && r0[i].z == 0u && lreq[i].y == 1u) r0[i].z = lres[i];
}

// lang[k] = the def whose `#[lang = "..."]` string is LANG_TEXT[LANG_OFF[k]..LANG_OFF[k + 1]]: sized, meta_sized,
// pointee_sized.
kernel void ty_lang_find(
    device const uint* lang_tok [[buffer(0)]],
    device const uint* tlo_b    [[buffer(1)]],
    device const uint* thi_b    [[buffer(2)]],
    device const uchar* src     [[buffer(3)]],
    device const uint* dof      [[buffer(4)]],
    device atomic_uint* lang    [[buffer(5)]],
    constant uint& n            [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint t = lang_tok[i];
    if (t == NONE || dof[i] == NONE) return;
    uint lo = tlo_b[t] + 1u, len = thi_b[t] - tlo_b[t] - 2u;
    for (uint k = 0u; k < N_LANG_FIND; k++) {  // fuel: bounded
        uint a = LANG_OFF[k], b = LANG_OFF[k + 1u];
        if (b - a != len) continue;
        bool same = true;
        for (uint j = 0u; same && j < len; j++) same = (src[lo + j] == LANG_TEXT[a + j]);  // fuel: bounded (len = b - a)
        if (same) atomic_store_explicit(&lang[k], dof[i], memory_order_relaxed);
    }
}
