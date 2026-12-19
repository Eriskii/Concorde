// Preparation: which nodes take part in lowering (W nodes), the generics tables, and each W node's inputs.
//
// A W node is an arena node whose lowering result is an `out` word: types, const leaves, fn parameter lists
// (`SIG`) and `self` parameters. `wrec[w] = (node, first kid, kid count, op)`, `winfo[w] = (explicit-arg window
// start, explicit arg count, extra, spare)`; kids are W nodes whose results the node needs, stored in `wkids` as
// the signed distance `kid - w`, so a copy of a contiguous W range (an instance) keeps its internal links.

// Fused NONE-fill of the four per-node tables that need NONE sentinel values (1 coalesced dispatch instead of 4;
// `pout` and `gident` start zero-filled and are only read on live `plist`/`olist` entries written in `generics`).
kernel void ty_fill_nodes(
    device uint* wpos     [[buffer(0)]],
    device uint* ppos     [[buffer(1)]],
    device uint* dof      [[buffer(2)]],
    device uint* lang_tok [[buffer(3)]],
    constant uint& n      [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    wpos[i] = NONE;
    ppos[i] = NONE;
    dof[i] = NONE;
    lang_tok[i] = NONE;
}

// ---- classification ----------------------------------------------------------------------------------------------

// The lowering op of arena node n, or 0 if it is not a W node.
TY_INLINE uint w_op(device const uint* head, device const uint* parent, device const uint* size, uint n, thread TyFuel* fu) {
    uint h = head[n];
    switch (kind_of(h)) {
        case K_TY_PATH: {
            uint p = parent[n];
            if (p != NONE && kind_of(head[p]) == K_IMPL && (flags_of(head[p]) & A_F_TRAIT) != 0u) {
                uint c = p + 1u, end = p + size[p], f = 0u;
                while (c < end && !is_ty_kind(kind_of(head[c]))) {
                    FUEL_STEP(fu, f, TRAIT_PATH);
                    c += size[c];
                }
                if (c == n) return OP_TRAITREF;
            }
            return OP_PATH;
        }
        case K_TY_REF: return OP_REF;
        case K_TY_PTR: return OP_PTR;
        case K_TY_SLICE: return OP_SLICE;
        case K_TY_TUPLE: return OP_TUPLE;
        case K_TY_ARRAY: return OP_ARRAY;
        case K_TY_PAREN: return OP_PAREN;
        case K_TY_FN: return OP_FN_PTR;
        case K_TY_NEVER: return OP_NEVER;
        case K_TY_INFER: return OP_INFER;
        case K_TY_DYN: return OP_DYN;
        // An expanded pattern type (`pattern_type!(T is P)`): the splice puts its base type first, and it is lowered
        // as that type (`concorde-front` splice/types.rs). Any other type macro left here was not expanded. CPU twin:
        // `classify::ty_macro_op`.
        case K_TY_MACRO: return (size[n] > 1u && is_ty_kind(kind_of(head[n + 1u]))) ? OP_PAREN : OP_UNSUPPORTED;
        case K_TY_IMPL: case K_TY_TYPEOF: return OP_UNSUPPORTED;
        case K_ARRAY_LEN: return OP_ARRAY_LEN;
        case K_CONST_ARG: return OP_CONST_ARG;
        case K_PARAMS: return OP_SIG;
        case K_SELF_PARAM: return OP_SELF_PARAM;
        case K_TRAIT_BOUND: return OP_BOUND;
        case K_PATH_SEG: return (flags_of(h) & A_F_PAREN_ARGS) != 0u ? OP_PAREN_SEG : 0u;
        case K_TYPE_ALIAS: {
            // An associated type of a trait: its projection `<Self as Trait>::Name` is the self type of its bounds.
            uint il = parent[n];
            uint tr = (il == NONE || kind_of(head[il]) != K_ITEM_LIST) ? NONE : parent[il];
            return (tr != NONE && kind_of(head[tr]) == K_TRAIT) ? OP_ASSOC_SELF : 0u;
        }
        default: return 0u;
    }
}

kernel void ty_classify(
    device const uint* head   [[buffer(0)]],
    device const uint* parent [[buffer(1)]],
    device const uint* size   [[buffer(2)]],
    device const uint* dead   [[buffer(3)]],
    device uchar* mask        [[buffer(4)]],
    constant PrepParams& p    [[buffer(5)]],
    constant uint& base       [[buffer(6)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint tid [[thread_position_in_grid]]
) {
    uint i = base + tid;
    if (i >= p.n_nodes) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_classify, TY_CAP_ty_classify);
    thread TyFuel* fu = &tf;
    uint k = kind_of(head[i]);
    bool maybe = is_ty_kind(k) || k == K_ARRAY_LEN || k == K_CONST_ARG || k == K_PARAMS || k == K_SELF_PARAM ||
                 k == K_TYPE_PARAM || k == K_CONST_PARAM || is_owner_kind(k) || k == K_TRAIT_BOUND ||
                 (k == K_PATH_SEG && (flags_of(head[i]) & A_F_PAREN_ARGS) != 0u);
    bool alive = maybe && node_alive(dead, parent, i, p.has_dead, fu);
    uint wop = alive ? w_op(head, parent, size, i, fu) : 0u;
    bool psrc = false;
    if (alive) {
        if (k == K_TRAIT_BOUND) {
            uint pk = kind_of(head[parent[i]]);
            psrc = pk == K_TYPE_PARAM || pk == K_WHERE_TYPE || pk == K_TRAIT || pk == K_TYPE_ALIAS;
        } else if (k == K_TYPE_PARAM || k == K_CONST_PARAM || k == K_TRAIT) {
            psrc = true;
        } else if (k == K_TYPE_ALIAS) {
            psrc = (wop == OP_ASSOC_SELF);
        }
    }
    uchar m = (wop != 0u ? 1u : 0u)
            | ((alive && (k == K_TYPE_PARAM || k == K_CONST_PARAM)) ? 2u : 0u)
            | ((alive && is_owner_kind(k)) ? 4u : 0u)
            | (psrc ? 8u : 0u);
    mask[i] = m;
}

// Counts (w, p, o, s) bits per 1024-node block from the packed 1-byte/node `mask` buffer.
kernel void ty_pack4_blocks(
    device const uchar* mask  [[buffer(0)]],
    device uint4* block_tot   [[buffer(1)]],
    constant uint& n          [[buffer(2)]],
    uint lid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]]
) {
    threadgroup uint4 sg_tot[32];
    uint base = tg_id * 1024u + lid * 4u;
    uchar m0 = (base + 0u < n) ? mask[base + 0u] : 0u;
    uchar m1 = (base + 1u < n) ? mask[base + 1u] : 0u;
    uchar m2 = (base + 2u < n) ? mask[base + 2u] : 0u;
    uchar m3 = (base + 3u < n) ? mask[base + 3u] : 0u;
    uint4 t = uint4(
        (m0 & 1u) + (m1 & 1u) + (m2 & 1u) + (m3 & 1u),
        ((m0 >> 1) & 1u) + ((m1 >> 1) & 1u) + ((m2 >> 1) & 1u) + ((m3 >> 1) & 1u),
        ((m0 >> 2) & 1u) + ((m1 >> 2) & 1u) + ((m2 >> 2) & 1u) + ((m3 >> 2) & 1u),
        ((m0 >> 3) & 1u) + ((m1 >> 3) & 1u) + ((m2 >> 3) & 1u) + ((m3 >> 3) & 1u)
    );
    uint4 st = uint4(simd_sum(t.x), simd_sum(t.y), simd_sum(t.z), simd_sum(t.w));
    if (lane == 0u) sg_tot[sg_id] = st;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        uint4 x = (lane < sg_count) ? sg_tot[lane] : uint4(0u);
        uint4 bt = uint4(simd_sum(x.x), simd_sum(x.y), simd_sum(x.z), simd_sum(x.w));
        if (lane == 0u) block_tot[tg_id] = bt;
    }
}

// Exclusive uint4 prefix sum over 1024 elements per TG (256 threads x 4).
kernel void ty_pack4_scan(
    device const uint4* in_data  [[buffer(0)]],
    device uint4* out_data       [[buffer(1)]],
    device uint4* block_sums     [[buffer(2)]],
    constant uint& n             [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]]
) {
    threadgroup uint4 sg_tot[32];
    uint base = tg_id * 1024u + lid * 4u;
    uint4 v0 = (base + 0u < n) ? in_data[base + 0u] : uint4(0u);
    uint4 v1 = (base + 1u < n) ? in_data[base + 1u] : uint4(0u);
    uint4 v2 = (base + 2u < n) ? in_data[base + 2u] : uint4(0u);
    uint4 v3 = (base + 3u < n) ? in_data[base + 3u] : uint4(0u);
    uint4 s = v0 + v1 + v2 + v3;
    uint4 se = uint4(
        simd_prefix_exclusive_sum(s.x), simd_prefix_exclusive_sum(s.y),
        simd_prefix_exclusive_sum(s.z), simd_prefix_exclusive_sum(s.w)
    );
    uint4 st = uint4(simd_sum(s.x), simd_sum(s.y), simd_sum(s.z), simd_sum(s.w));
    if (lane == 0u) sg_tot[sg_id] = st;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        uint4 x = (lane < sg_count) ? sg_tot[lane] : uint4(0u);
        uint4 sge = uint4(
            simd_prefix_exclusive_sum(x.x), simd_prefix_exclusive_sum(x.y),
            simd_prefix_exclusive_sum(x.z), simd_prefix_exclusive_sum(x.w)
        );
        uint4 bt = uint4(simd_sum(x.x), simd_sum(x.y), simd_sum(x.z), simd_sum(x.w));
        if (lane < sg_count) sg_tot[lane] = sge;
        if (lane == 0u) block_sums[tg_id] = bt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 off = sg_tot[sg_id] + se;
    if (base + 0u < n) out_data[base + 0u] = off;
    if (base + 1u < n) out_data[base + 1u] = off + v0;
    if (base + 2u < n) out_data[base + 2u] = off + v0 + v1;
    if (base + 3u < n) out_data[base + 3u] = off + v0 + v1 + v2;
}

kernel void ty_pack4_add(
    device uint4* data              [[buffer(0)]],
    device const uint4* block_offs  [[buffer(1)]],
    constant uint& n                [[buffer(2)]],
    uint lid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint4 add = block_offs[tg_id];
    uint base = tg_id * 1024u + lid * 4u;
    if (base + 0u < n) data[base + 0u] += add;
    if (base + 1u < n) data[base + 1u] += add;
    if (base + 2u < n) data[base + 2u] += add;
    if (base + 3u < n) data[base + 3u] += add;
}

// Re-reads 1-byte `mask`, computes intra-block uint4 prefix sums in registers/TG memory (zero offsets buffer!),
// and scatters ascending node indices into `wlist`, `plist`, `olist`, `slist` in one pass.
kernel void ty_pack4_scatter(
    device const uchar* mask        [[buffer(0)]],
    device const uint4* block_offs  [[buffer(1)]],
    device uint* wlist              [[buffer(2)]],
    device uint* plist              [[buffer(3)]],
    device uint* olist              [[buffer(4)]],
    device uint* slist              [[buffer(5)]],
    constant uint& n                [[buffer(6)]],
    uint lid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]]
) {
    threadgroup uint4 sg_tot[32];
    uint base = tg_id * 1024u + lid * 4u;
    uchar m0 = (base + 0u < n) ? mask[base + 0u] : 0u;
    uchar m1 = (base + 1u < n) ? mask[base + 1u] : 0u;
    uchar m2 = (base + 2u < n) ? mask[base + 2u] : 0u;
    uchar m3 = (base + 3u < n) ? mask[base + 3u] : 0u;
    uint4 t = uint4(
        (m0 & 1u) + (m1 & 1u) + (m2 & 1u) + (m3 & 1u),
        ((m0 >> 1) & 1u) + ((m1 >> 1) & 1u) + ((m2 >> 1) & 1u) + ((m3 >> 1) & 1u),
        ((m0 >> 2) & 1u) + ((m1 >> 2) & 1u) + ((m2 >> 2) & 1u) + ((m3 >> 2) & 1u),
        ((m0 >> 3) & 1u) + ((m1 >> 3) & 1u) + ((m2 >> 3) & 1u) + ((m3 >> 3) & 1u)
    );
    uint4 se = uint4(
        simd_prefix_exclusive_sum(t.x), simd_prefix_exclusive_sum(t.y),
        simd_prefix_exclusive_sum(t.z), simd_prefix_exclusive_sum(t.w)
    );
    uint4 st = uint4(simd_sum(t.x), simd_sum(t.y), simd_sum(t.z), simd_sum(t.w));
    if (lane == 0u) sg_tot[sg_id] = st;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        uint4 x = (lane < sg_count) ? sg_tot[lane] : uint4(0u);
        uint4 sge = uint4(
            simd_prefix_exclusive_sum(x.x), simd_prefix_exclusive_sum(x.y),
            simd_prefix_exclusive_sum(x.z), simd_prefix_exclusive_sum(x.w)
        );
        if (lane < sg_count) sg_tot[lane] = sge;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 off = block_offs[tg_id] + sg_tot[sg_id] + se;
    uchar ms[4] = {m0, m1, m2, m3};
    for (uint k = 0u; k < 4u; k++) {  // fuel: bounded
        uint idx = base + k;
        uchar m = ms[k];
        if (m == 0u) continue;
        if (m & 1u) wlist[off.x++] = idx;
        if (m & 2u) plist[off.y++] = idx;
        if (m & 4u) olist[off.z++] = idx;
        if (m & 8u) slist[off.w++] = idx;
    }
}

// wpos[node] = w for W nodes, NONE otherwise (wpos is pre-filled with NONE); wrec[w] = (node, 0, 0, op).
kernel void ty_wscatter(
    device const uint* wlist  [[buffer(0)]],
    device const uint* head   [[buffer(1)]],
    device const uint* parent [[buffer(2)]],
    device const uint* size   [[buffer(3)]],
    device uint* wpos         [[buffer(4)]],
    device uint4* wrec        [[buffer(5)]],
    constant uint& n          [[buffer(6)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint w [[thread_position_in_grid]]
) {
    if (w >= n) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_wscatter, TY_CAP_ty_wscatter);
    thread TyFuel* fu = &tf;
    uint node = wlist[w];
    wpos[node] = w;
    wrec[w] = uint4(node, 0u, 0u, w_op(head, parent, size, node, fu));
}

// ppos[node] = index of the header path at that node (ppos is pre-filled with NONE).
kernel void ty_pathmap(
    device const uint* pnode [[buffer(0)]],
    device uint* ppos        [[buffer(1)]],
    constant uint& n         [[buffer(2)]],
    uint p [[thread_position_in_grid]]
) {
    if (p >= n) return;
    ppos[pnode[p]] = p;
}

// ---- generics ----------------------------------------------------------------------------------------------------
// ginfo[node] = (own count, parent owner, total count, flags: 1 = trait) for live owner nodes (`olist`); non-owners
// remain zero-initialized (no reader inspects `.y` on non-owners).
// pidx[node] = index of a live type/const parameter (`plist`), or NONE when not under an owner's generics.

kernel void ty_gen_owners(
    device const uint* olist  [[buffer(0)]],
    device const uint* head   [[buffer(1)]],
    device const uint* parent [[buffer(2)]],
    device const uint* size   [[buffer(3)]],
    device uint4* ginfo       [[buffer(4)]],
    constant uint& n          [[buffer(5)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint o [[thread_position_in_grid]]
) {
    if (o >= n) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_gen_owners, TY_CAP_ty_gen_owners);
    thread TyFuel* fu = &tf;
    uint i = olist[o];
    uint k = kind_of(head[i]);
    uint own = own_count(head, size, i, fu);
    uint po = parent_owner(head, parent, i);
    uint total = own + (po != NONE ? own_count(head, size, po, fu) : 0u);
    ginfo[i] = uint4(own, po, total, k == K_TRAIT ? 1u : 0u);
}

kernel void ty_gen_params(
    device const uint* plist  [[buffer(0)]],
    device const uint* head   [[buffer(1)]],
    device const uint* parent [[buffer(2)]],
    device const uint* size   [[buffer(3)]],
    device const uint4* ginfo [[buffer(4)]],
    device uint* pidx         [[buffer(5)]],
    constant uint& n          [[buffer(6)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint q [[thread_position_in_grid]]
) {
    if (q >= n) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_gen_params, TY_CAP_ty_gen_params);
    thread TyFuel* fu = &tf;
    uint i = plist[q];
    pidx[i] = NONE;
    uint g = parent[i];
    uint owner = (g == NONE) ? NONE : parent[g];
    if (owner != NONE && kind_of(head[g]) == K_GENERICS && is_owner_kind(kind_of(head[owner]))) {
        uint rank = 0u, f = 0u;
        uint c = g + 1u;
        while (c < i) {
            FUEL_STEP(fu, f, GEN_RANK);
            uint ck = kind_of(head[c]);
            if (ck == K_TYPE_PARAM || ck == K_CONST_PARAM) rank++;
            c += size[c];
        }
        uint po = parent_owner(head, parent, owner);
        uint base = (po != NONE) ? ginfo[po].x : 0u;
        pidx[i] = base + (kind_of(head[owner]) == K_TRAIT ? 1u : 0u) + rank;
    }
}

// Unpacks `(w, p, o, s)` totals from `ty_pack4_scan`, clamps to `(nw, np, no, ns)` and records overflow bits in status[0].
kernel void ty_clamp(
    device const uint4* totals [[buffer(0)]],
    device uint* cw [[buffer(1)]],
    device uint* cp [[buffer(2)]],
    device uint* co [[buffer(3)]],
    device uint* cs [[buffer(4)]],
    device uint* status [[buffer(5)]],
    constant uint4& lim [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    uint4 t = totals[0];
    if (t.x > lim.x) { t.x = lim.x; status[0] |= 4u; }
    if (t.y > lim.y) { t.y = lim.y; status[0] |= 8u; }
    if (t.z > lim.z) { t.z = lim.z; status[0] |= 16u; }
    if (t.w > lim.w) { t.w = lim.w; status[0] |= 64u; }
    cw[0] = t.x;
    cp[0] = t.y;
    co[0] = t.z;
    cs[0] = t.w;
}

kernel void ty_clamp_kids(
    device uint* ck [[buffer(0)]],
    device uint* status [[buffer(1)]],
    constant uint& lim [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    if (ck[0] > lim) { ck[0] = lim; status[0] |= 32u; }
}

// dof[node] = the def at that node (dof is pre-filled with NONE).
kernel void ty_defmap(
    device const uint4* d0 [[buffer(0)]],
    device uint* dof       [[buffer(1)]],
    constant uint& n       [[buffer(2)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= n) return;
    dof[d0[d].x] = d;
}
