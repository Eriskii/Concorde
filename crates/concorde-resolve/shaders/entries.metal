// Stage 4: name table entries. Every item with a name at module level (or an enum variant, or a trait item)
// creates entries (container, namespace, name) -> (res, vis); imports create three entries each (one per
// namespace) that start unresolved. The entries are sorted by the host with the radix sort afterwards.

kernel void res_ent_items(
    device const uint*  head     [[buffer(0)]],
    device const uint*  parent   [[buffer(1)]],
    device const uint*  size     [[buffer(2)]],
    device const uint*  payload  [[buffer(3)]],
    device const uint*  dead     [[buffer(4)]],
    device const uint*  iflags   [[buffer(5)]],
    device const uint*  s_def    [[buffer(6)]],
    device const uint*  s_ent    [[buffer(7)]],
    device const uint4* d0       [[buffer(8)]],
    device const uint4* d1       [[buffer(9)]],
    device const uint*  dvis     [[buffer(10)]],
    device const uint4* cinfo    [[buffer(11)]],
    device const uint*  croot    [[buffer(12)]],
    device const uint*  croot_def[[buffer(13)]],
    device const ulong* ext_key  [[buffer(14)]],
    device const uint*  ext_val  [[buffer(15)]],
    device ulong*       ekey     [[buffer(16)]],
    device uint*        eval     [[buffer(17)]],
    device uint*        evis     [[buffer(18)]],
    constant Params&    P        [[buffer(19)]],
    device atomic_uint* status   [[buffer(20)]],
    device uint4*       dyn_ext  [[buffer(21)]],
    device atomic_uint* pool     [[buffer(22)]],
    constant uint&      n        [[buffer(BUF_N)]],
    uint kt [[thread_position_in_grid]]
) {
    // Part `P.part` of the dispatch (`part_range`; the threads past its share return).
    uint2 pr = part_range(n, P.part, P.parts);
    uint k = pr.x + kt;
    if (k >= pr.y) return;
    uint f = iflags[k];
    uint nent = (f >> IF_NENT_SHIFT) & 3u;
    if ((f & IF_DEF) == 0u || nent == 0u) return;
    RFuel ovf = rfuel(pool, RCAP(P, ENT_ITEMS));
    Arena a = { head, parent, size, head, payload };
    uint d = s_def[k];
    uint e = s_ent[k];
    uint4 info = d0[d];
    uint kd = def_kind_of(info);
    uint node = info.x;
    uint par = info.w;
    if (par != NONE && def_kind_of(d0[par]) == DK_FOREIGN_MOD) par = d0[par].w;
    uint crate = d1[d].z;
    uint cont = (par == NONE) ? NONE : d1[par].y;
    if (cont == NONE || e + nent > P.entries_cap) {
        atomic_fetch_or_explicit(&status[ST_OVERFLOW], cont == NONE ? 64u : 16u, memory_order_relaxed);
        return;
    }
    uint name = info.z;
    uint vis = dvis[d];
    uint ns0 = NS_TYPE;
    uint res0 = res_make(RC_DEF, d);
    switch (kd) {
        case DK_FN: case DK_CONST: case DK_STATIC: case DK_ASSOC_FN: case DK_ASSOC_CONST: ns0 = NS_VALUE; break;
        case DK_MACRO: ns0 = NS_MACRO; break;
        case DK_EXTERN_CRATE: {
            uint src = payload[node];                 // the crate's own name (the alias is the binding name)
            uint target = (src == SYM_SELF_LOWER) ? crate : ext_lookup(ext_key, ext_val, P.n_ext, crate, src, ovf);
            uint rd = (target == NONE) ? NONE : croot_def[target];
            // Keep the host table for `extern crate` source lookups; paths prefer crate-root aliases,
            // so record only aliases that add or override a host binding.
            if (target != NONE && d0[par].w == NONE && name != src
                && ext_lookup(ext_key, ext_val, P.n_ext, crate, name, ovf) != target) {
                // Past the table's rows: an overflow, and the run is repeated with a larger table.
                uint row = atomic_fetch_add_explicit(&status[ST_DYN_EXT], 1u, memory_order_relaxed);
                if (row < P.dyn_cap) dyn_ext[row] = uint4(crate, info.z, target, 0u);
                else atomic_fetch_or_explicit(&status[ST_OVERFLOW], 32u, memory_order_relaxed);
            }
            if (rd == NONE) {
                atomic_fetch_add_explicit(&status[ST_UNRESOLVED], 1u, memory_order_relaxed);
                res0 = ABSENT;
            } else {
                res0 = res_make(RC_DEF, rd);
            }
            break;
        }
        default: break;
    }
    bool rules = (kd == DK_MACRO) && kind_of(head[node]) == K_MACRO_RULES;
    if (rules) {
        // macro_rules: private name in its module, and (macro_export) a public one in the crate root.
        ekey[e] = ent_key(cont, NS_MACRO, name, P.sym_bits);
        eval[e] = res0;
        // Like rustc: the textual binding of a macro_rules is public if exported, else visible in the crate.
        evis[e] = (nent > 1u) ? PUBLIC : croot[crate];
        if (nent > 1u) {
            ekey[e + 1u] = ent_key(croot[crate], NS_MACRO, name, P.sym_bits);
            eval[e + 1u] = res0;
            evis[e + 1u] = PUBLIC;
        }
        return;
    }
    ekey[e] = ent_key(cont, ns0, name, P.sym_bits);
    eval[e] = res0;
    evis[e] = vis;
    if (nent > 1u) {
        // The constructor of a tuple or unit struct / variant: its visibility is the least visible of the item's and
        // its fields' (non_exhaustive structs: crate-local).
        uint cv = vis;
        if (kd == DK_STRUCT) {
            uint fields = find_child(a, node, K_FIELDS, ovf);
            if (fields != NONE) {
                uint module = d1[d].x;
                uint end = fields + a.size[fields];
                uint f = 0u;
                for (uint c = fields + 1; c < end; c += a.size[c]) {
                    if (!rtake(ovf, ++f > FUEL_KIDS)) break;
                    if (kind_of(a.head[c]) != K_FIELD) continue;
                    if (P.has_dead != 0u && dead[c] != 0u) continue;
                    cv = vis_min(cinfo, cv, node_vis(a, cinfo, croot, c, module, ovf), ovf);
                }
            }
            if ((def_attrs_of(info) & DA_NON_EXHAUSTIVE) != 0u && cv == PUBLIC) cv = croot[crate];
        }
        ekey[e + 1u] = ent_key(cont, NS_VALUE, name, P.sym_bits);
        eval[e + 1u] = res0;
        evis[e + 1u] = cv;
    }
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&status[ST_FUEL], 1u, memory_order_relaxed);
}

// After the sort: entries in sorted order (value, visibility), the sorted position of every original entry, the
// entry range of every container, and the number of duplicate keys.
kernel void res_ent_post(
    device const ulong* ekey    [[buffer(0)]],   // sorted
    device const uint*  perm    [[buffer(1)]],   // original index of every sorted entry
    device const uint*  pre_val [[buffer(2)]],
    device const uint*  pre_vis [[buffer(3)]],
    device uint*        eval    [[buffer(4)]],
    device uint*        evis    [[buffer(5)]],
    device uint*        epos    [[buffer(6)]],
    device atomic_uint* seg     [[buffer(7)]],   // uint2 per container, written word by word
    constant Params&    P       [[buffer(8)]],
    device atomic_uint* status  [[buffer(9)]],
    constant uint&      n       [[buffer(BUF_N)]],
    uint e [[thread_position_in_grid]]
) {
    if (e >= n) return;
    uint o = perm[e];
    eval[e] = pre_val[o];
    evis[e] = pre_vis[o];
    epos[o] = e;
    uint sh = P.sym_bits + 2u;
    ulong key = ekey[e];
    uint c = uint(key >> sh);
    if (e == 0u || uint(ekey[e - 1u] >> sh) != c) atomic_store_explicit(&seg[2u * c], e, memory_order_relaxed);
    if (e + 1u == n || uint(ekey[e + 1u] >> sh) != c) atomic_store_explicit(&seg[2u * c + 1u], e + 1u, memory_order_relaxed);
    if (e > 0u && ekey[e - 1u] == key) atomic_fetch_add_explicit(&status[ST_DUPLICATES], 1u, memory_order_relaxed);
}

// The `extern crate core;` / `extern crate std;` the compiler injects into every crate root: one entry per crate,
// appended to the entry list (single thread; the count is read and extended on the GPU).
kernel void res_synth_entries(
    device const uint*  croot      [[buffer(0)]],
    device const uint*  croot_def  [[buffer(1)]],
    device const uint4* crates     [[buffer(2)]],
    device const ulong* ext_key    [[buffer(3)]],
    device const uint*  ext_val    [[buffer(4)]],
    device const uint*  wk_inject  [[buffer(5)]],   // (core symbol, std symbol)
    device ulong*       ekey       [[buffer(6)]],
    device uint*        eval       [[buffer(7)]],
    device uint*        evis       [[buffer(8)]],
    device uint*        counts     [[buffer(9)]],
    constant Params&    P          [[buffer(10)]],
    device atomic_uint* pool       [[buffer(11)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    RFuel ovf = rfuel(pool, RCAP(P, SYNTH));
    uint e = counts[SLOT_ENTRIES];
    for (uint c = 0; c < P.n_crates; c++) {
        if (!rtake(ovf, false)) break;
        uint flags = crates[c].w;
        bool no_core = (flags & 256u) != 0u, no_std = (flags & 512u) != 0u;
        if (no_core) continue;
        uint name = no_std ? wk_inject[0] : wk_inject[1];
        if (name == NONE) continue;
        uint target = ext_lookup(ext_key, ext_val, P.n_ext, c, name, ovf);
        if (target == NONE || e >= P.entries_cap) continue;
        ekey[e] = ent_key(croot[c], NS_TYPE, name, P.sym_bits);
        eval[e] = res_make(RC_DEF, croot_def[target]);
        evis[e] = croot[c];
        e++;
    }
    counts[SLOT_ENTRIES] = e;
}
