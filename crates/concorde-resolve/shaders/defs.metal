// Stages 2 and 3: classify the selected nodes, number the defs, build the def table, containers and visibilities.

kernel void res_classify(
    device const uint*  head    [[buffer(0)]],
    device const uint*  parent  [[buffer(1)]],
    device const uint*  size    [[buffer(2)]],
    device const uint*  payload [[buffer(3)]],
    device const uint*  inode   [[buffer(4)]],
    device const uint4* crates  [[buffer(5)]],
    device const uint*  wk      [[buffer(6)]],
    device uint*        iflags  [[buffer(7)]],
    device uint*        ipar    [[buffer(8)]],
    device uint*        s_def   [[buffer(9)]],
    device uint*        s_imp   [[buffer(10)]],
    device uint*        s_ent   [[buffer(11)]],
    constant Params&    P       [[buffer(12)]],
    device atomic_uint* status  [[buffer(13)]],
    device atomic_uint* pool    [[buffer(14)]],
    constant uint&      n       [[buffer(BUF_N)]],
    uint kt [[thread_position_in_grid]]
) {
    // Part `P.part` of the dispatch (`part_range`; the threads past its share return).
    uint2 pr = part_range(n, P.part, P.parts);
    uint k = pr.x + kt;
    if (k >= pr.y) return;
    if (!fuel_alive(pool)) return;
    RFuel ovf = rfuel(pool, RCAP(P, CLASSIFY));
    Arena a = { head, parent, size, head, payload };
    uint i = inode[k];
    uint h = head[i];
    uint kd = kind_of(h);
    uint fl = flags_of(h);
    bool root = false;
    if (kd == K_FILE) {
        for (uint c = 0; c < P.n_crates; c++) {
            if (!rtake(ovf, false)) break;
            if (crates[c].x == i) root = true;
        }
    }
    uint pn = (kd == K_FILE) ? NONE : def_ancestor(a, i, ovf);
    uint pk = (pn == NONE) ? 0u : kind_of(head[pn]);
    uint ek = pk;
    if (pk == K_EXTERN_BLOCK && (kd == K_FN || kd == K_STATIC || kd == K_TYPE_ALIAS)) {
        uint en = def_ancestor(a, pn, ovf);
        ek = (en == NONE) ? 0u : kind_of(head[en]);
    }
    uint ctx = (ek == K_MOD || ek == K_FILE) ? 1u : (ek == K_TRAIT) ? 2u : (ek == K_ENUM) ? 3u : 0u;
    bool is_def = (kd == K_FILE) ? root : (kd != K_USE_TREE && is_def_kind(kd));
    bool is_imp = (kd == K_USE_TREE) && ctx == 1u;
    bool is_glob = is_imp && (fl & A_F_GLOB) != 0u;
    bool is_cont = is_def && (kd == K_MOD || kd == K_ENUM || kd == K_TRAIT || kd == K_FILE);
    bool ctor = (kd == K_STRUCT || kd == K_VARIANT) && (fl & A_F_NAMED) == 0u;
    uint name = payload[i];
    uint nent = 0;
    switch (kd) {
        case K_STRUCT: nent = (ctx == 1u) ? (ctor ? 2u : 1u) : 0u; break;
        case K_UNION: case K_ENUM: case K_TRAIT: case K_MOD: case K_MACRO2: case K_STATIC:
            nent = (ctx == 1u) ? 1u : 0u;
            break;
        case K_FN: case K_TYPE_ALIAS: nent = (ctx == 1u || ctx == 2u) ? 1u : 0u; break;
        case K_CONST: nent = ((ctx == 1u || ctx == 2u) && name != SYM_UNDERSCORE) ? 1u : 0u; break;
        case K_MACRO_RULES:
            // A name in its own module (textual scope, found by `use name;` and `pub(crate) use name;`), and for
            // #[macro_export] one more in the crate root.
            nent = (ctx == 1u) ? 1u + (((attr_bits(a, i, wk, ovf) & DA_MACRO_EXPORT) != 0u) ? 1u : 0u) : 0u;
            break;
        case K_VARIANT: nent = (ctx == 3u) ? (ctor ? 2u : 1u) : 0u; break;
        case K_EXTERN_CRATE: {
            uint nm = find_child(a, i, K_NAME, ovf);
            uint alias = (nm == NONE) ? NONE : payload[nm];
            nent = (ctx == 1u && alias != SYM_UNDERSCORE) ? 1u : 0u;
            break;
        }
        case K_USE_TREE: nent = is_imp ? (is_glob ? 0u : 3u) : 0u; break;
        default: break;
    }
    iflags[k] = (is_def ? IF_DEF : 0u) | (is_imp ? IF_IMP : 0u) | (is_glob ? IF_GLOB : 0u) | (is_cont ? IF_CONT : 0u)
        | (ctx << IF_CTX_SHIFT) | (nent << IF_NENT_SHIFT) | (root ? IF_ROOT : 0u) | (ctor ? IF_CTOR : 0u);
    ipar[k] = pn;
    s_def[k] = is_def ? 1u : 0u;
    s_imp[k] = is_imp ? 1u : 0u;
    s_ent[k] = nent;
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&status[ST_FUEL], 1u, memory_order_relaxed);
}

// d -> dnode[d] and the def's kind, attributes and name; the parent comes in the next kernel.
kernel void res_def_scatter(
    device const uint*  head    [[buffer(0)]],
    device const uint*  parent  [[buffer(1)]],
    device const uint*  size    [[buffer(2)]],
    device const uint*  payload [[buffer(3)]],
    device const uint*  inode   [[buffer(4)]],
    device const uint4* crates  [[buffer(5)]],
    device const uint*  cname   [[buffer(6)]],
    device const uint*  wk      [[buffer(7)]],
    device const uint*  iflags  [[buffer(8)]],
    device const uint*  ipar    [[buffer(9)]],
    device const uint*  s_def   [[buffer(10)]],
    device uint*        dnode   [[buffer(11)]],
    device uint4*       dinfo   [[buffer(12)]],   // (node, kind | attrs << 8, name, crate) until the parent is known
    constant Params&    P       [[buffer(13)]],
    device atomic_uint* status  [[buffer(14)]],
    device atomic_uint* pool    [[buffer(15)]],
    constant uint&      n       [[buffer(BUF_N)]],
    uint kt [[thread_position_in_grid]]
) {
    // Part `P.part` of the dispatch (`part_range`; the threads past its share return).
    uint2 pr = part_range(n, P.part, P.parts);
    uint k = pr.x + kt;
    if (k >= pr.y) return;
    uint f = iflags[k];
    if ((f & IF_DEF) == 0u) return;
    uint d = s_def[k];
    if (d >= P.defs_cap) { atomic_fetch_or_explicit(&status[ST_OVERFLOW], 4u, memory_order_relaxed); return; }
    if (!fuel_alive(pool)) return;
    RFuel ovf = rfuel(pool, RCAP(P, DEF_SCATTER));
    Arena a = { head, parent, size, head, payload };
    uint i = inode[k];
    uint kd = kind_of(head[i]);
    uint fl = flags_of(head[i]);
    uint pn = ipar[k];
    uint pk = (pn == NONE) ? 0u : kind_of(head[pn]);
    bool assoc = (pk == K_TRAIT || pk == K_IMPL);
    uint dkind = 0u;
    uint name = payload[i];
    switch (kd) {
        case K_FILE: dkind = DK_MOD; break;
        case K_MOD: dkind = DK_MOD; break;
        case K_STRUCT: dkind = DK_STRUCT; break;
        case K_UNION: dkind = DK_UNION; break;
        case K_ENUM: dkind = DK_ENUM; break;
        case K_VARIANT: dkind = DK_VARIANT; break;
        case K_TRAIT: dkind = (fl & A_F_ALIAS) != 0u ? DK_TRAIT_ALIAS : DK_TRAIT; break;
        case K_TYPE_ALIAS: dkind = assoc ? DK_ASSOC_TY : (pk == K_EXTERN_BLOCK ? DK_FOREIGN_TY : DK_TY_ALIAS); break;
        case K_FN: dkind = assoc ? DK_ASSOC_FN : DK_FN; break;
        case K_CONST: dkind = assoc ? DK_ASSOC_CONST : DK_CONST; break;
        case K_STATIC: dkind = DK_STATIC; break;
        case K_IMPL: dkind = DK_IMPL; name = NONE; break;
        case K_MACRO_RULES: case K_MACRO2: dkind = DK_MACRO; break;
        case K_EXTERN_CRATE: {
            dkind = DK_EXTERN_CRATE;
            uint nm = find_child(a, i, K_NAME, ovf);
            if (nm != NONE) name = payload[nm];
            break;
        }
        case K_EXTERN_BLOCK: dkind = DK_FOREIGN_MOD; name = NONE; break;
        case K_FIELD: dkind = DK_FIELD; break;
        case K_TYPE_PARAM: dkind = DK_TY_PARAM; break;
        case K_CONST_PARAM: dkind = DK_CONST_PARAM; break;
        default: break;
    }
    uint crate = crate_of_node(crates, P.n_crates, i, ovf);
    if (kd == K_FILE && crate != NONE) name = cname[crate];
    uint attrs = (kd == K_FILE) ? 0u : attr_bits(a, i, wk, ovf);
    if ((f & IF_CTOR) != 0u) attrs |= DA_HAS_CTOR;
    if (((f >> IF_CTX_SHIFT) & 3u) != 0u && ((f >> IF_NENT_SHIFT) & 3u) != 0u) attrs |= DA_IN_TABLE;
    dnode[d] = i;
    dinfo[d] = uint4(i, dkind | (attrs << 8), name, crate);
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&status[ST_FUEL], 1u, memory_order_relaxed);
}

// Parent def of every def, and the container flag.
kernel void res_def_parent(
    device const uint*  head    [[buffer(0)]],
    device const uint*  parent  [[buffer(1)]],
    device const uint*  size    [[buffer(2)]],
    device const uint*  dnode   [[buffer(3)]],
    device const uint4* dinfo   [[buffer(4)]],
    device const uint4* crates  [[buffer(5)]],
    device const uint*  mf_file [[buffer(6)]],
    device const uint*  mf_decl [[buffer(7)]],
    device uint4*       d0      [[buffer(8)]],    // (node, kind | attrs << 8, name, parent)
    device uint*        s_cont  [[buffer(9)]],
    constant Params&    P       [[buffer(10)]],
    device atomic_uint* status  [[buffer(11)]],
    device atomic_uint* pool    [[buffer(12)]],
    constant uint&      n       [[buffer(BUF_N)]],
    uint dt [[thread_position_in_grid]]
) {
    // Part `P.part` of the dispatch (`part_range`; the threads past its share return).
    uint2 pr = part_range(n, P.part, P.parts);
    uint d = pr.x + dt;
    if (d >= pr.y) return;
    if (!fuel_alive(pool)) return;
    RFuel ovf = rfuel(pool, RCAP(P, DEF_PARENT));
    Arena a = { head, parent, size, head, head };
    uint4 in = dinfo[d];
    uint i = in.x;
    uint kd = kind_of(head[i]);
    uint pn = (kd == K_FILE) ? NONE : def_ancestor(a, i, ovf);
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&status[ST_FUEL], 1u, memory_order_relaxed);
    uint par = NONE;
    if (pn != NONE) {
        if (kind_of(head[pn]) == K_FILE) {
            bool root = false;
            for (uint c = 0; c < P.n_crates; c++) {
                if (!rtake(ovf, false)) break;
                if (crates[c].x == pn) root = true;
            }
            if (root) {
                par = def_of_node(dnode, n, pn, ovf);
            } else {
                uint j = lower_bound_u32(mf_file, P.n_mf, pn, ovf);
                if (j < P.n_mf && mf_file[j] == pn) par = def_of_node(dnode, n, mf_decl[j], ovf);
            }
        } else {
            par = def_of_node(dnode, n, pn, ovf);
        }
    }
    d0[d] = uint4(i, in.y, in.z, par);
    uint dk = in.y & 0xFFu;
    s_cont[d] = (dk == DK_MOD || dk == DK_ENUM || dk == DK_TRAIT) ? 1u : 0u;
}
