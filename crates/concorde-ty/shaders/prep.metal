// Preparation: which nodes take part in lowering (W nodes), the generics tables, and each W node's inputs.
//
// A W node is an arena node whose lowering result is an `out` word: types, const leaves, fn parameter lists
// (`SIG`) and `self` parameters. `wrec[w] = (node, first kid, kid count, op)`, `winfo[w] = (explicit-arg window
// start, explicit arg count, extra, spare)`; kids are W nodes whose results the node needs, stored in `wkids` as
// the signed distance `kid - w`, so a copy of a contiguous W range (an instance) keeps its internal links.

// Fused NONE-fill of all six per-node tables (1 coalesced dispatch instead of 6).
kernel void ty_fill_nodes(
    device uint* wpos     [[buffer(0)]],
    device uint* ppos     [[buffer(1)]],
    device uint* pout     [[buffer(2)]],
    device uint* gident   [[buffer(3)]],
    device uint* dof      [[buffer(4)]],
    device uint* lang_tok [[buffer(5)]],
    constant uint& n      [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    wpos[i] = NONE;
    ppos[i] = NONE;
    pout[i] = NONE;
    gident[i] = NONE;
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
    device uint* wflag        [[buffer(4)]],
    device uint* pflag        [[buffer(5)]],
    device uint* oflag        [[buffer(6)]],
    constant PrepParams& p    [[buffer(7)]],
    constant uint& base       [[buffer(8)]],
    device uint* sflag        [[buffer(9)]],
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
    wflag[i] = wop != 0u ? 1u : 0u;
    pflag[i] = (alive && (k == K_TYPE_PARAM || k == K_CONST_PARAM)) ? 1u : 0u;
    oflag[i] = (alive && is_owner_kind(k)) ? 1u : 0u;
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
    sflag[i] = psrc ? 1u : 0u;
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
// ginfo[node] = (own count, parent owner, total count, flags: 1 = trait) for owner kinds, else zeros;
// pidx[node] = index of a type/const parameter (parent owner's parameters first, then `Self`, then own).

kernel void ty_gen_info(
    device const uint* head   [[buffer(0)]],
    device const uint* parent [[buffer(1)]],
    device const uint* size   [[buffer(2)]],
    device uint4* ginfo       [[buffer(3)]],
    device uint* pidx         [[buffer(4)]],
    constant PrepParams& p    [[buffer(5)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n_nodes) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_gen_info, TY_CAP_ty_gen_info);
    thread TyFuel* fu = &tf;
    uint k = kind_of(head[i]);
    pidx[i] = NONE;
    if (is_owner_kind(k)) {
        uint own = own_count(head, size, i, fu);
        uint po = parent_owner(head, parent, i);
        uint total = own + (po != NONE ? own_count(head, size, po, fu) : 0u);
        ginfo[i] = uint4(own, po, total, k == K_TRAIT ? 1u : 0u);
    } else {
        ginfo[i] = uint4(0u, NONE, 0u, 0u);
    }
    if (k == K_TYPE_PARAM || k == K_CONST_PARAM) {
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
            uint base = (po != NONE) ? own_count(head, size, po, fu) : 0u;
            pidx[i] = base + (kind_of(head[owner]) == K_TRAIT ? 1u : 0u) + rank;
        }
    }
}

// Clamps the counts to the limits (so later kernels never write past a buffer) and records the overflow in status[0].
// lim = (nw, np, no, kids)
kernel void ty_clamp(
    device uint* cw [[buffer(0)]],
    device uint* cp [[buffer(1)]],
    device uint* co [[buffer(2)]],
    device uint* status [[buffer(3)]],
    constant uint4& lim [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    if (cw[0] > lim.x) { cw[0] = lim.x; status[0] |= 4u; }
    if (cp[0] > lim.y) { cp[0] = lim.y; status[0] |= 8u; }
    if (co[0] > lim.z) { co[0] = lim.z; status[0] |= 16u; }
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
