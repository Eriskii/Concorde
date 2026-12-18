// The header pass of the body resolver: what collect needs from the bodies, before every body's paths are resolved.
// Collect reads the body resolver's records only for the type paths and trait bounds in the headers of items declared
// inside bodies. One thread per body walks the body like `res_body_paths`, but skips every item-free body subtree (the
// splice's NOT_HEADER flag, bit 0 of `flags`): such a subtree declares no item and no `use`, so the blocks and nested
// items in scope at the nodes it visits are the full walk's, and it gives those nodes the same records. It writes
// records only for TY_PATH and TRAIT_BOUND nodes, which never read locals (their first segment is in the type
// namespace), so it keeps none and leaves the owner fn's parameters out. Twin: `src/twin/heads.rs`; the merge is
// `res_body_merge`.

inline bool is_head_path(uint k) { return k == K_TY_PATH || k == K_TRAIT_BOUND; }

// Per body: its number of header records, at `counts[t]` (and 0 locals at `counts[n + 1 + t]`, the layout of
// `res_body_count`).
kernel void res_head_count(
    device const uint*  head   [[buffer(0)]],
    device const uint*  size   [[buffer(2)]],
    device const uint*  bodies [[buffer(3)]],   // body leaf nodes, then the body each thread takes (2n words)
    device uint*        counts [[buffer(4)]],
    device atomic_uint* cstat  [[buffer(5)]],   // BST_FUEL if a walk ran out of fuel, then the command buffer's pool
    device const uint*  flags  [[buffer(6)]],   // the splice's node flags (bit 0: NOT_HEADER)
    constant uint4&     np     [[buffer(BUF_N)]],   // the bodies, and the part (`part_range`) this dispatch takes
    uint tid0 [[thread_position_in_grid]]
) {
    uint n = np.x;
    uint2 pr = part_range(n, np.y, np.z);
    uint tid = pr.x + tid0;
    if (tid >= pr.y) return;
    RFuel ovf = rfuel(&cstat[1], RES_CAP_HEAD_COUNT);
    uint t = bodies[n + tid];
    uint b = bodies[t];
    uint end = b + size[b];
    uint cnt = 0, f = 0;
    for (uint i = b + 1u; i < end; i++) {
        if (!rtake(ovf, ++f > FUEL_WALK)) break;
        uint k = kind_of(head[i]);
        if (k == K_FN_BODY || k == K_CONST_INIT || (flags[i] & 1u) != 0u) { i += size[i] - 1u; continue; }
        if (is_head_path(k)) cnt++;
    }
    counts[t] = cnt;
    counts[n + 1u + t] = 0u;
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_or_explicit(cstat, BST_FUEL, memory_order_relaxed);
}

// The bindings of `res_body_paths`, with the node flags in place of the locals slice.
kernel void res_head_paths(
    TAB_PARAMS,
    device const uint*  head      [[buffer(17)]],
    device const uint*  parent    [[buffer(18)]],
    device const uint*  size      [[buffer(19)]],
    device const uint*  tok_lo    [[buffer(20)]],
    device const uint*  payload   [[buffer(21)]],
    device const uint4* d0        [[buffer(22)]],
    device const uint4* crates    [[buffer(23)]],
    device const uint*  bodies    [[buffer(24)]],
    device const uint*  boff      [[buffer(25)]],
    device uint4*       bout      [[buffer(26)]],
    device const uint*  tok_ctx   [[buffer(27)]],
    constant Params&    P         [[buffer(28)]],
    device const uint*  flags     [[buffer(29)]],
    device const uint*  ctx_crate [[buffer(30)]],
    uint tid0 [[thread_position_in_grid]]
) {
    uint2 pr = part_range(P.n_bodies, P.part, P.parts);
    uint tid = pr.x + tid0;
    if (tid >= pr.y) return;
    device atomic_uint* pool = &tstatus[P.pool];
    RFuel ovf = rfuel(pool, RES_CAP_HEAD_PATHS);
    uint out_cap = P.out_cap;
    Arena a = { head, parent, size, tok_lo, payload };
    Tab t = MAKE_TAB(P);
    uint bi = bodies[P.n_bodies + tid];
    uint b = bodies[bi];
    uint out = boff[bi];
    uint out_end = boff[bi + 1u];
    // Bodies with zero header paths need no owner/scope/body walk (`twin::head_paths` matches).
    if (out == out_end) {
        bout[out_cap + bi] = uint4(0u);
        return;
    }
    uint n_defs = P.n_defs;
    uint hy = P.has_hyg;
    uint st = 0;
    uint up = parent[b];
    uint fu = 0u;
    while (up != NONE && !is_def_kind(kind_of(head[up]))) {
        if (!rtake(ovf, ++fu > FUEL_UP)) { up = NONE; break; }
        up = parent[up];
    }
    uint d = (up == NONE) ? NONE : def_of_node0(d0, n_defs, up, ovf);
    uint end = b + size[b];
    if (d == NONE) {
        for (uint r = out; r < out_end; r++) {
            if (!rtake(ovf, false)) break;
            bout[r] = uint4(0u);
        }
        bout[out_cap + bi] = uint4(st | BST_OWNER | status_of(ovf), 0u, 0u, 0u);
        return;
    }
    uint m = t.d1[d].x;
    uint cr = t.d1[d].z;
    if (m == NONE) m = t.d1[d].y;
    uint ed = crates[cr].w & 3u;
    uint2 blocks[BODY_BLOCKS];
    uint nb = 0u;
    uint nested_until = 0u;
    uint nested_def = NONE;
    NameCache nc;
    for (uint q = 0; q < NAME_CACHE; q++) nc.key[q] = uint4(NONE);

    // Items and `use`s of the blocks around the owner, as in `res_body_paths`.
    {
        uint2 anc[BODY_BLOCKS];
        uint na = 0;
        uint q = parent[up];
        uint fa = 0u;
        while (q != NONE && na < BODY_BLOCKS) {
            if (!rtake(ovf, ++fa > FUEL_UP)) break;
            if (kind_of(head[q]) == K_MOD) break;   // a module declared in a body starts a new scope
            if (kind_of(head[q]) == K_E_BLOCK) {
                uint bm = block_scope_mask(a, q, ovf);
                if (bm != 0u) anc[na++] = uint2(q, bm);
            }
            q = parent[q];
        }
        if (na == BODY_BLOCKS && q != NONE) st |= BST_BLOCKS;
        for (uint r = na; r > 0u; r--) blocks[nb++] = anc[r - 1u];
    }

    uint fw = 0u;
    for (uint i = b + 1u; i < end; i++) {
        if (!rtake(ovf, ++fw > FUEL_WALK)) break;
        uint k = kind_of(head[i]);
        if (k == K_FN_BODY || k == K_CONST_INIT || (flags[i] & 1u) != 0u) { i += size[i] - 1u; continue; }
        while (nb > 0u && i >= blocks[nb - 1u].x + size[blocks[nb - 1u].x]) nb--;
        if (is_def_kind(k) && k != K_TYPE_PARAM && k != K_CONST_PARAM && k != K_FIELD && k != K_VARIANT && k != K_MACRO_RULES) {
            nested_until = max(nested_until, i + size[i]);
            nested_def = def_of_node0(d0, n_defs, i, ovf);
        }
        bool nested = i < nested_until;
        uint dd = (nested && nested_def != NONE) ? nested_def : d;
        if (k == K_E_BLOCK) {
            uint bm = block_scope_mask(a, i, ovf);
            if (bm != 0u) {
                if (nb < BODY_BLOCKS) blocks[nb++] = uint2(i, bm); else st |= BST_BLOCKS;
            }
            continue;
        }
        if (!is_head_path(k)) continue;
        Words wd;
        node_words(t, a, i, k, cr, tok_ctx, ctx_crate, hy, wd, ovf);
        // A nested item in a module declared in the body: that module's scope, no blocks (`module_scope`).
        uint mmd = m, nbd = nb;
        if (nested && nested_def != NONE) {
            uint dm = t.d1[nested_def].x;
            if (dm != NONE && dm != m) { mmd = dm; nbd = 0u; }
        }
        PathOut o = resolve_words(t, a, d0, n_defs, wd, 0u, nc, blocks, nbd, d, dd, mmd, cr, ed, tok_ctx, ctx_crate,
                                  hy, ovf);
        o = def_site(t, a, d0, n_defs, crates, wd, i, k, dd, mmd, tok_ctx, ctx_crate, hy, P.n_ctx, o, ovf);
        if (o.rest > PF_REST_MASK) o.rest = PF_REST_MASK;
        if (out < out_end) bout[out++] = uint4(i, o.res, o.flags | o.rest, 0u); else st |= BST_OUT;
    }
    for (uint r = out; r < out_end; r++) {
        if (!rtake(ovf, false)) break;
        bout[r] = uint4(0u);
    }
    bout[out_cap + bi] = uint4(st | status_of(ovf), 0u, 0u, 0u);
}
