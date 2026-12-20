// T2: the impl index. One record per impl (`irec0 = (def, trait def | NONE, self type, flags)`, `irec1 = (simplified
// self type, trait ref list, 0, 0)`), trait impls sorted by (trait, simplified self type) with per-trait segments and
// the blanket impls (`impl<T> Tr for T`) at the end of each, inherent impls sorted by simplified self type, and the
// specialization parent of every impl of a trait that has `default` items or a `default impl`.
//
// Simplified type = `kind << 24 | payload` (rustc's `SimplifiedType`): ADT / foreign def, int and float widths,
// tuple and fn pointer arity, mutability of references and pointers; BLANKET (all ones) for parameters, projections
// and anything else that can unify with every type.

#define SIMP_BLANKET 0xFFFFFFFFu
#define IF_NEG 1u
#define IF_DEFAULT_IMPL 2u
#define IF_DEFAULT_ITEMS 4u
#define IF_UNSAFE 8u
#define IF_CONST 16u
#define IF_TRAIT 32u
#define IF_ERROR 64u

TY_INLINE uint simp_of(device const uint4* ents, device const uint* pool, uint ty) {
    if (ty == 0u || ty == UNSET || (ty & CONST_TAG) != 0u) return SIMP_BLANKET;
    uint4 e = ents[ty];
    switch (e.x) {
        case TK_BOOL: return 1u << 24;
        case TK_CHAR: return 2u << 24;
        case TK_STR: return 3u << 24;
        case TK_NEVER: return 4u << 24;
        case TK_INT: return (5u << 24) | e.y;
        case TK_UINT: return (6u << 24) | e.y;
        case TK_FLOAT: return (7u << 24) | e.y;
        case TK_TUPLE: return (8u << 24) | pool[e.y - 1u];
        case TK_ARRAY: return 9u << 24;
        case TK_SLICE: return 10u << 24;
        case TK_PTR_CONST: return 11u << 24;
        case TK_PTR_MUT: return (11u << 24) | 1u;
        case TK_REF: return 12u << 24;
        case TK_REF_MUT: return (12u << 24) | 1u;
        case TK_FN_PTR: return (13u << 24) | (pool[e.y - 1u] - 2u);
        case TK_ADT: return (14u << 24) | (e.y & 0xFFFFFFu);
        case TK_FOREIGN: return (15u << 24) | (e.y & 0xFFFFFFu);
        case TK_DYN: return (16u << 24) | (pool[e.y] & 0xFFFFFFu);  // the principal trait (all ones if none)
        case TK_FN_DEF: return (17u << 24) | (e.y & 0xFFFFFFu);
        case TK_CLOSURE: return (18u << 24) | (e.y & 0xFFFFFFu);
        default: return SIMP_BLANKET;
    }
}

// Flag impls within `olist[0..co]` (every owner in `olist` is already alive and in ascending arena order, ~40x smaller
// than scanning all arena nodes).
kernel void ix_flag(
    device const uint* olist  [[buffer(0)]],
    device const uint* head   [[buffer(1)]],
    device uint* flag         [[buffer(2)]],
    constant uint& n          [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    flag[i] = (kind_of(head[olist[i]]) == K_IMPL) ? 1u : 0u;
}

// Records of the impls in `ilist` (arena nodes). tflag / hflag mark trait and inherent impls.
kernel void ix_rec(
    device const uint* ilist  [[buffer(0)]],
    device const uint* head   [[buffer(1)]],
    device const uint* size   [[buffer(2)]],
    device const uint* wpos   [[buffer(3)]],
    device const uint* out    [[buffer(4)]],
    device const uint* ppos   [[buffer(5)]],
    device const uint* pres   [[buffer(6)]],
    device const uint4* ents  [[buffer(7)]],
    device const uint* pool   [[buffer(8)]],
    device const uint* abits  [[buffer(9)]],
    device const uint* dof    [[buffer(10)]],
    device uint4* irec0       [[buffer(11)]],
    device uint4* irec1       [[buffer(12)]],
    device uint* tflag        [[buffer(13)]],
    device uint* hflag        [[buffer(14)]],
    device atomic_uint* trait_special [[buffer(15)]],
    constant uint& n          [[buffer(16)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ix_rec, TY_CAP_ix_rec);
    thread TyFuel* fu = &tf;
    uint node = ilist[i];
    uint fl = flags_of(head[node]);
    bool is_trait = (fl & A_F_TRAIT) != 0u;
    uint tys[2] = {NONE, NONE};
    uint nt = 0u;
    uint c = node + 1u, end = node + size[node], f = 0u;
    uint items_default = 0u;
    while (c < end) {
        FUEL_STEP(fu, f, IMPL_KIDS);
        uint ck = kind_of(head[c]);
        if (is_ty_kind(ck) && nt < 2u) tys[nt++] = c;
        if (ck == K_ITEM_LIST) {
            uint x = c + 1u, xend = c + size[c], fx = 0u;
            while (x < xend) {
                FUEL_STEP(fu, fx, IMPL_ITEMS);
                if ((flags_of(head[x]) & A_F_DEFAULT) != 0u) items_default = 1u;
                x += size[x];
            }
        }
        c += size[c];
    }
    uint self_node = tys[is_trait ? 1u : 0u];
    uint w = (self_node == NONE) ? NONE : wpos[self_node];
    uint self_ty = (w == NONE) ? 0u : out[w];
    uint trait_def = NONE, tref = 0u;
    if (is_trait && tys[0] != NONE) {
        uint p = ppos[tys[0]];
        if (p != NONE && res_class(pres[p]) == RC_DEF) trait_def = res_payload(pres[p]);
        uint tw = wpos[tys[0]];
        tref = (tw == NONE) ? 0u : out[tw];
    }
    uint flags = 0u;
    if ((fl & A_F_NEG) != 0u || (abits[node] & (1u << 7)) != 0u) flags |= IF_NEG;
    if ((fl & A_F_DEFAULT) != 0u) flags |= IF_DEFAULT_IMPL;
    if (items_default != 0u) flags |= IF_DEFAULT_ITEMS;
    if ((fl & A_F_UNSAFE) != 0u) flags |= IF_UNSAFE;
    if ((fl & A_F_CONST) != 0u) flags |= IF_CONST;
    if (is_trait) flags |= IF_TRAIT;
    if (self_ty == 0u || self_ty == UNSET || (ents[self_ty].w & TF_HAS_ERROR) != 0u) flags |= IF_ERROR;
    uint simp = simp_of(ents, pool, self_ty);
    irec0[i] = uint4(dof[node], trait_def, self_ty, flags);
    irec1[i] = uint4(simp, tref, node, 0u);
    tflag[i] = is_trait ? 1u : 0u;
    hflag[i] = is_trait ? 0u : 1u;
    if (is_trait && trait_def != NONE && (items_default != 0u || (fl & A_F_DEFAULT) != 0u))
        atomic_store_explicit(&trait_special[trait_def], 1u, memory_order_relaxed);
}

// keys of trait impls: (trait << 32 | simp); values: the record index.
kernel void ix_tkeys(
    device const uint* tlist  [[buffer(0)]],
    device const uint4* irec0 [[buffer(1)]],
    device const uint4* irec1 [[buffer(2)]],
    device ulong* tkeys       [[buffer(3)]],
    device uint* tvals        [[buffer(4)]],
    constant uint& ndefs      [[buffer(6)]],
    constant uint& n          [[buffer(5)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    uint i = tlist[j];
    uint tr = irec0[i].y;
    tkeys[j] = (ulong(tr == NONE ? ndefs : tr) << 32) | ulong(irec1[i].x);
    tvals[j] = i;
}

kernel void ix_hkeys(
    device const uint* hlist  [[buffer(0)]],
    device const uint4* irec1 [[buffer(1)]],
    device uint* hkeys        [[buffer(2)]],
    device uint* hvals        [[buffer(3)]],
    constant uint& n          [[buffer(4)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    uint i = hlist[j];
    hkeys[j] = irec1[i].x;
    hvals[j] = i;
}

// Per-trait segments of the sorted trait impls: lo, blanket start, hi (exclusive); and a flag per new (trait, simp).
kernel void ix_tbound(
    device const ulong* tkeys [[buffer(0)]],
    device uint* trait_lo     [[buffer(1)]],
    device uint* trait_bl     [[buffer(2)]],
    device uint* trait_hi     [[buffer(3)]],
    device uint* segflag      [[buffer(4)]],
    constant uint& n          [[buffer(5)]],
    constant uint& ndefs      [[buffer(6)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    ulong k = tkeys[j];
    uint tr = uint(k >> 32), sp = uint(k);
    bool first = (j == 0u) || uint(tkeys[j - 1u] >> 32) != tr;
    bool last = (j + 1u == n) || uint(tkeys[j + 1u] >> 32) != tr;
    segflag[j] = (j == 0u || tkeys[j - 1u] != k) ? 1u : 0u;
    if (tr >= ndefs) return;
    if (first) trait_lo[tr] = j;
    if (last) trait_hi[tr] = j + 1u;
    if (sp == SIMP_BLANKET && (first || uint(tkeys[j - 1u]) != SIMP_BLANKET)) trait_bl[tr] = j;
}

kernel void ix_hbound(
    device const uint* hkeys [[buffer(0)]],
    device uint* segflag     [[buffer(1)]],
    constant uint& n         [[buffer(2)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    segflag[j] = (j == 0u || hkeys[j - 1u] != hkeys[j]) ? 1u : 0u;
}

// ---- specialization parents -------------------------------------------------------------------------------------

// Does the header (trait ref list) `pat` match every instance... i.e. is `pat` at least as general as `tgt`? Params of
// `pat` bind consistently to subtrees of `tgt`; everything else must be identical.
TY_INLINE bool header_ge(device const uint4* ents, device const uint* pool, uint pat, uint tgt, thread TyFuel* fu) {
    if (pat == 0u || tgt == 0u || pool[pat - 1u] != pool[tgt - 1u]) return false;
    uint binds[16];
    for (uint k = 0u; k < 16u; k++) binds[k] = UNSET;  // fuel: bounded
    uint sp[64], st[64];
    uint top = 0u;
    uint len = pool[pat - 1u];
    if (len > 64u) return false;
    for (uint k = 0u; k < len; k++) { sp[top] = pool[pat + k]; st[top] = pool[tgt + k]; top++; }  // fuel: bounded (len <= 64)
    for (uint f = 0u; top > 0u;) {
        FUEL_STEP(fu, f, MATCH);
        top--;
        uint p = sp[top], t = st[top];
        if (p == t) continue;
        if (((p ^ t) & CONST_TAG) != 0u) return false;
        if ((p & CONST_TAG) != 0u) {
            uint pc = p & ~CONST_TAG;
            if (pc == 0u || pool[pc - 1u] < 2u || pool[pc] != CK_PARAM) return false;
            uint idx = pool[pc + 1u];
            if (idx >= 16u) return false;
            if (binds[idx] == UNSET) binds[idx] = t; else if (binds[idx] != t) return false;
            continue;
        }
        uint4 pe = ents[p], te = ents[t];
        if (pe.x == TK_PARAM) {
            if (pe.y >= 16u) return false;
            if (binds[pe.y] == UNSET) binds[pe.y] = t; else if (binds[pe.y] != t) return false;
            continue;
        }
        if ((pe.w & TF_HAS_PARAM) == 0u) return false;  // no parameters and not identical
        if (pe.x != te.x) return false;
        switch (pe.x) {
            case TK_SLICE: case TK_PTR_CONST: case TK_PTR_MUT: case TK_REF: case TK_REF_MUT:
                if (top >= 64u) return false;
                sp[top] = pe.y; st[top] = te.y; top++;
                break;
            case TK_ARRAY:
                if (top + 2u > 64u) return false;
                sp[top] = pe.y; st[top] = te.y; top++;
                sp[top] = CONST_TAG | pe.z; st[top] = CONST_TAG | te.z; top++;
                break;
            case TK_TUPLE: case TK_FN_PTR: case TK_ADT: case TK_ALIAS_PROJ: {
                uint pl = (pe.x == TK_TUPLE || pe.x == TK_FN_PTR) ? pe.y : pe.z;
                uint tl = (te.x == TK_TUPLE || te.x == TK_FN_PTR) ? te.y : te.z;
                if ((pe.x == TK_ADT || pe.x == TK_ALIAS_PROJ) && pe.y != te.y) return false;
                uint m = pool[pl - 1u];
                uint start = (pe.x == TK_FN_PTR) ? 1u : 0u;
                if (m != pool[tl - 1u] || m < start) return false;
                if (pe.x == TK_FN_PTR && (pe.z != te.z || pool[pl] != pool[tl])) return false;
                if (top + (m - start) > 64u) return false;
                for (uint k = start; k < m; k++) { sp[top] = pool[pl + k]; st[top] = pool[tl + k]; top++; }  // fuel: bounded (top + m <= 64)
                break;
            }
            default: return false;
        }
    }
    return top == 0u;
}

// specialization parent of the trait impl at sorted position j: the most specific impl of the same trait whose
// header is more general (record index), or NONE. Only for traits with `default` items.
// Because `tkeys` is sorted by `(trait, simp)` with blankets (`SIMP_BLANKET`) at `trait_bl[tr]..hi`, only impls
// in the same `simp` bucket or in the blanket tail can have `header_ge(tref_x, tref_i)`.
kernel void ix_spec(
    device const ulong* tkeys [[buffer(0)]],
    device const uint* tvals  [[buffer(1)]],
    device const uint4* irec0 [[buffer(2)]],
    device const uint4* irec1 [[buffer(3)]],
    device const uint* trait_lo [[buffer(4)]],
    device const uint* trait_hi [[buffer(5)]],
    device const uint* trait_special [[buffer(6)]],
    device const uint4* ents  [[buffer(7)]],
    device const uint* pool   [[buffer(8)]],
    device uint* spec_parent  [[buffer(9)]],
    constant uint& n          [[buffer(10)]],
    constant uint& ndefs      [[buffer(11)]],
    device const uint* trait_bl [[buffer(12)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    uint i = tvals[j];
    spec_parent[i] = NONE;
    ulong kj = tkeys[j];
    uint tr = uint(kj >> 32);
    if (tr >= ndefs || trait_special[tr] == 0u) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ix_spec, TY_CAP_ix_spec);
    thread TyFuel* fu = &tf;
    uint lo = trait_lo[tr], hi = trait_hi[tr], bl = trait_bl[tr];
    uint sp_i = uint(kj);
    uint tref_i = irec1[i].y;
    uint best = NONE;
    // Candidate range 1: same `simp` bucket (if `sp_i == SIMP_BLANKET`, this IS `bl..hi`).
    uint seg_lo = j, seg_hi = j + 1u;
    if (sp_i == SIMP_BLANKET) {
        seg_lo = (bl != NONE) ? bl : hi;
        seg_hi = hi;
    } else {
        uint f_l = 0u;
        while (seg_lo > lo && uint(tkeys[seg_lo - 1u]) == sp_i) {
            FUEL_STEP(fu, f_l, SPEC_IMPLS);
            seg_lo--;
        }
        uint f_r = 0u;
        while (seg_hi < hi && uint(tkeys[seg_hi]) == sp_i) {
            FUEL_STEP(fu, f_r, SPEC_IMPLS);
            seg_hi++;
        }
    }
    uint f = 0u;
    for (uint pass = 0u; pass < 2u; pass++) {  // fuel: bounded (2 candidate ranges: same-simp + blankets)
        uint r_lo = (pass == 0u) ? seg_lo : ((sp_i != SIMP_BLANKET && bl != NONE) ? bl : hi);
        uint r_hi = (pass == 0u) ? seg_hi : hi;
        for (uint a = r_lo; a < r_hi; a++) {
            FUEL_STEP(fu, f, SPEC_IMPLS);
            uint x = tvals[a];
            if (x == i || (irec0[x].w & IF_NEG) != 0u) continue;
            uint tref_x = irec1[x].y;
            if (!header_ge(ents, pool, tref_x, tref_i, fu)) continue;
            bool strict = !header_ge(ents, pool, tref_i, tref_x, fu);
            // Equivalent headers: the impl with `default` items is the parent of the one without.
            if (!strict && !((irec0[x].w & (IF_DEFAULT_ITEMS | IF_DEFAULT_IMPL)) != 0u &&
                             (irec0[i].w & (IF_DEFAULT_ITEMS | IF_DEFAULT_IMPL)) == 0u)) continue;
            if (best == NONE) { best = x; continue; }
            uint tref_b = irec1[best].y;
            // `x` replaces `best` when it is more specific (best is at least as general as x, not the other way).
            if (header_ge(ents, pool, tref_b, tref_x, fu) && !header_ge(ents, pool, tref_x, tref_b, fu)) best = x;
        }
    }
    spec_parent[i] = best;
}
