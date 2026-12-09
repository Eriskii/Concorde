// Solver preparation: per-def tables derived from the T1/T2 results.
//
//   dx[def] = (type_of, lang kind, first predicate row in `psort`, predicate row count)
//   dy[def] = (generics total, own generics, flags `DYF_*`, parent def | NONE)
//   assoc table: sorted keys (parent def << 32 | ns << 31 | name) -> assoc item def
//   psort: predicate row indices sorted by owner def


// Per def: dy, and dx.x (type_of) for everything but impls; dx.y/z/w initialised.
kernel void sv_defs(
    device const uint4* d0     [[buffer(0)]],
    device const uint* head    [[buffer(1)]],
    device const uint* size    [[buffer(2)]],
    device const uint4* ginfo  [[buffer(3)]],
    device const uint* wpos    [[buffer(4)]],
    device const uint* out     [[buffer(5)]],
    device const uint* abits   [[buffer(6)]],
    device uint4* dx           [[buffer(7)]],
    device uint4* dy           [[buffer(8)]],
    constant uint& n           [[buffer(9)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= n) return;
    uint4 df = d0[d];
    uint node = df.x, dkind = df.y & 0xFFu, parent = df.w;
    uint ty = 0u, fl = 0u, total = 0u, own = 0u;
    if (node != NONE) {
        uint h = head[node];
        uint f = flags_of(h);
        uint4 gi = ginfo[node];
        total = gi.z;
        own = gi.x;
        uint src = NONE;
        switch (dkind) {
            case DK_FN: case DK_ASSOC_FN: src = find_child(head, size, node, K_PARAMS); break;
            case DK_TY_ALIAS: case DK_ASSOC_TY: case DK_FIELD: case DK_CONST: case DK_STATIC: case DK_ASSOC_CONST:
                for (uint c = node + 1u, end = node + size[node]; c < end; c += size[c]) {
                    if (is_ty_kind(kind_of(head[c]))) { src = c; break; }
                }
                break;
            default: break;
        }
        if (src != NONE) {
            uint w = wpos[src];
            if (w != NONE && out[w] != UNSET) ty = out[w];
        }
        if (dkind == DK_TRAIT && (f & A_F_AUTO) != 0u) fl |= DYF_AUTO;
        if (dkind == DK_TRAIT && (abits[node] & (1u << 11)) != 0u) fl |= DYF_COINDUCTIVE;
        if (dkind == DK_ASSOC_FN || dkind == DK_ASSOC_TY || dkind == DK_ASSOC_CONST) {
            if (parent != NONE) {
                uint pk = d0[parent].y & 0xFFu;
                if (pk == DK_TRAIT) fl |= DYF_IN_TRAIT;
                if (pk == DK_IMPL) fl |= DYF_IN_IMPL;
            }
            bool has = dkind == DK_ASSOC_FN ? (f & A_F_HAS_BODY) != 0u : dkind == DK_ASSOC_CONST ? (f & A_F_HAS_INIT) != 0u : (f & A_F_HAS_TYPE) != 0u;
            if (has) fl |= DYF_HAS_VALUE;
        }
    }
    dx[d] = uint4(ty, 0u, NONE, 0u);
    dy[d] = uint4(total, own, fl, parent);
}

// Impl records: type_of an impl is its self type.
kernel void sv_impl_ty(
    device const uint4* irec0 [[buffer(0)]],
    device uint4* dx          [[buffer(1)]],
    constant uint& n          [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint4 r = irec0[i];
    if (r.x != NONE) dx[r.x].x = r.z;
}

// Lang items: node -> def, kind = index + 1 into the LANG2 table (generated into the header).
kernel void sv_lang(
    device const uint* lang_tok [[buffer(0)]],
    device const uint* tlo_b    [[buffer(1)]],
    device const uint* thi_b    [[buffer(2)]],
    device const uchar* src     [[buffer(3)]],
    device const uint* dof      [[buffer(4)]],
    device uint4* dx            [[buffer(5)]],
    constant uint& n            [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint t = lang_tok[i];
    if (t == NONE || dof[i] == NONE) return;
    uint lo = tlo_b[t] + 1u, len = thi_b[t] - tlo_b[t] - 2u;
    for (uint k = 0u; k < N_LANG2; k++) {
        uint a = LANG2_OFF[k], b = LANG2_OFF[k + 1u];
        if (b - a != len) continue;
        bool same = true;
        for (uint j = 0u; same && j < len; j++) same = (src[lo + j] == LANG2_TEXT[a + j]);
        if (same) dx[dof[i]].y = k + 1u;
    }
}

// Assoc items: flag + key.
kernel void sv_aflag(
    device const uint4* d0 [[buffer(0)]],
    device uint* flag      [[buffer(1)]],
    constant uint& n       [[buffer(2)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= n) return;
    uint4 df = d0[d];
    uint k = df.y & 0xFFu;
    uint pk = df.w == NONE ? 0u : (d0[df.w].y & 0xFFu);
    flag[d] = ((k == DK_ASSOC_FN || k == DK_ASSOC_TY || k == DK_ASSOC_CONST) && (pk == DK_TRAIT || pk == DK_IMPL)) ? 1u : 0u;
}

kernel void sv_akeys(
    device const uint* alist [[buffer(0)]],
    device const uint4* d0   [[buffer(1)]],
    device ulong* akeys      [[buffer(2)]],
    device uint* avals       [[buffer(3)]],
    constant uint& n         [[buffer(4)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    uint d = alist[j];
    uint4 df = d0[d];
    uint ns = ((df.y & 0xFFu) == DK_ASSOC_TY) ? 0u : 1u;
    akeys[j] = (ulong(df.w) << 32) | (ulong(ns) << 31) | ulong(df.z & 0x7FFFFFFFu);
    avals[j] = d;
}

// Predicate rows sorted by owner def: keys.
kernel void sv_pkeys(
    device const uint4* prow0 [[buffer(0)]],
    device const uint* dof    [[buffer(1)]],
    device uint* pkeys        [[buffer(2)]],
    device uint* pvals        [[buffer(3)]],
    constant uint& n          [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint d = dof[prow0[i].x];
    pkeys[i] = d;  // NONE sorts last
    pvals[i] = i;
}

kernel void sv_pbound(
    device const uint* pkeys [[buffer(0)]],
    device uint4* dx         [[buffer(1)]],
    constant uint& n         [[buffer(2)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    uint d = pkeys[j];
    if (d == NONE) return;
    bool first = (j == 0u) || pkeys[j - 1u] != d;
    bool last = (j + 1u == n) || pkeys[j + 1u] != d;
    if (first) dx[d].z = j;
    if (last) dx[d].w = j + 1u;  // end for now; the count is end - first, fixed by sv_pfix
}

kernel void sv_pfix(
    device uint4* dx   [[buffer(0)]],
    constant uint& n   [[buffer(1)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= n) return;
    uint4 x = dx[d];
    x.w = (x.z == NONE) ? 0u : x.w - x.z;
    dx[d] = x;
}

// Trait segments of the impl index, packed: (lo, blanket start, hi, special).
kernel void sv_tseg(
    device const uint* lo [[buffer(0)]],
    device const uint* bl [[buffer(1)]],
    device const uint* hi [[buffer(2)]],
    device const uint* sp [[buffer(3)]],
    device uint4* out     [[buffer(4)]],
    constant uint& n      [[buffer(5)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= n) return;
    out[d] = uint4(lo[d], bl[d], hi[d], sp[d]);
}

// Sorted trait impls as (trait, simplified self type, record, 0).
kernel void sv_tent(
    device const ulong* tkeys [[buffer(0)]],
    device const uint* tvals  [[buffer(1)]],
    device uint4* tent        [[buffer(2)]],
    constant uint& n          [[buffer(3)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    ulong k = tkeys[j];
    tent[j] = uint4(uint(k >> 32), uint(k), tvals[j], 0u);
}

// Sorted assoc items as (parent, ns << 31 | name, def, 0).
kernel void sv_aent(
    device const ulong* akeys [[buffer(0)]],
    device const uint* avals  [[buffer(1)]],
    device uint4* aent        [[buffer(2)]],
    constant uint& n          [[buffer(3)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    ulong k = akeys[j];
    aent[j] = uint4(uint(k >> 32), uint(k), avals[j], 0u);
}
