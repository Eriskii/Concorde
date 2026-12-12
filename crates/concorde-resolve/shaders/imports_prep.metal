// Stage 5: import records. Every use-tree leaf becomes an import (path segments, importer module, visibility, name);
// single imports also create their three name table entries (unresolved). Import indices: the first `n_crates`
// are the synthetic prelude imports (one per crate, written by the host and `res_croot`), real imports follow in
// arena order.

// Total segment words of an import and whether its trailing `self` is dropped (`use a::{self}`).
inline uint imp_seg_count(
    thread const Arena& a, uint leaf, thread uint& drop_self, thread bool& root_global, thread RFuel& ovf
) {
    uint chain[CHAIN_MAX];
    uint use_node;
    uint depth = tree_chain(a, leaf, chain, use_node);
    uint total = 0;
    for (uint i = 0; i < depth; i++) total += tree_segs(a, chain[i], ovf);
    root_global = (flags_of(a.head[chain[depth - 1u]]) & A_F_GLOBAL) != 0u;
    drop_self = 0u;
    uint nl = tree_segs(a, leaf, ovf);
    if (nl > 0u && total >= 2u && (flags_of(a.head[leaf]) & A_F_GLOB) == 0u) {
        // Last PATH_SEG child of the leaf.
        uint c = leaf + 1u, last = NONE;
        for (uint i = 0; i < nl; i++) {
            if (!rtake(ovf, false)) break;
            last = c;
            c += a.size[c];
        }
        if (last != NONE && a.payload[last] == SYM_SELF_LOWER) drop_self = 1u;
    }
    return total - drop_self + (root_global ? 1u : 0u);
}

kernel void res_imp_scatter(
    device const uint* iflags   [[buffer(0)]],
    device const uint* s_imp    [[buffer(1)]],
    device uint*       imp_item [[buffer(2)]],
    constant uint&     n        [[buffer(BUF_N)]],
    uint k [[thread_position_in_grid]]
) {
    if (k >= n) return;
    if ((iflags[k] & IF_IMP) != 0u) imp_item[s_imp[k]] = k;
}

kernel void res_imp_count(
    device const uint* head     [[buffer(0)]],
    device const uint* parent   [[buffer(1)]],
    device const uint* size     [[buffer(2)]],
    device const uint* payload  [[buffer(3)]],
    device const uint* inode    [[buffer(4)]],
    device const uint* imp_item [[buffer(5)]],
    device uint*       s_seg    [[buffer(6)]],
    device atomic_uint* status  [[buffer(7)]],
    device atomic_uint* pool    [[buffer(8)]],
    constant uint&     n        [[buffer(BUF_N)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    if (!fuel_alive(pool)) return;
    RFuel ovf = rfuel(pool, RES_CAP_IMP_COUNT);
    Arena a = { head, parent, size, head, payload };
    uint drop; bool rg;
    s_seg[j] = imp_seg_count(a, inode[imp_item[j]], drop, rg, ovf);
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&status[ST_FUEL], 1u, memory_order_relaxed);
}

kernel void res_imp_emit(
    device const uint*  head     [[buffer(0)]],
    device const uint*  parent   [[buffer(1)]],
    device const uint*  size     [[buffer(2)]],
    device const uint*  tok_lo   [[buffer(3)]],
    device const uint*  payload  [[buffer(4)]],
    device const uint*  inode    [[buffer(5)]],
    device const uint*  imp_item [[buffer(6)]],
    device const uint*  ipar     [[buffer(7)]],
    device const uint*  s_ent    [[buffer(8)]],
    device const uint*  s_seg    [[buffer(9)]],
    device const uint*  dnode    [[buffer(10)]],
    device const uint4* d1       [[buffer(11)]],
    device const uint4* cinfo    [[buffer(12)]],
    device const uint*  croot    [[buffer(13)]],
    device const uint4* crates   [[buffer(14)]],
    device const uint*  mf_file  [[buffer(15)]],
    device const uint*  mf_decl  [[buffer(16)]],
    device const uint*  wk       [[buffer(17)]],
    device const uint*  tok_ctx  [[buffer(18)]],
    device const uint*  ctx_crate[[buffer(19)]],
    device uint*        segw     [[buffer(20)]],
    device uint4*       imp0     [[buffer(21)]],
    device uint4*       imp1     [[buffer(22)]],
    device uint4*       imp2     [[buffer(23)]],
    device ulong*       ekey     [[buffer(24)]],
    device uint*        eval     [[buffer(25)]],
    device uint*        evis     [[buffer(26)]],
    device atomic_uint* explicit_pre [[buffer(27)]],   // per crate, then the overflow word, then this kernel's pool
    constant Params&    P        [[buffer(28)]],
    device const uint*  counts   [[buffer(29)]],
    constant uint&      n        [[buffer(BUF_N)]],
    uint jt [[thread_position_in_grid]]
) {
    // Part `P.part` of the dispatch (`part_range`; the threads past its share return).
    uint2 pr = part_range(n, P.part, P.parts);
    uint j = pr.x + jt;
    if (j >= pr.y) return;
    // Its own pool (it has no buffer slot left for the status words): explicit_pre[n_crates + 1].
    device atomic_uint* pool = &explicit_pre[P.n_crates + 1u];
    if (!fuel_alive(pool)) return;
    RFuel ovf = rfuel(pool, RCAP(P, IMP_EMIT));
    Arena a = { head, parent, size, tok_lo, payload };
    uint k = imp_item[j];
    uint leaf = inode[k];
    uint ik = P.n_crates + j;
    uint n_defs = counts[SLOT_DEFS];
    uint chain[CHAIN_MAX];
    uint use_node;
    uint depth = tree_chain(a, leaf, chain, use_node);
    uint drop; bool rg;
    uint nseg = imp_seg_count(a, leaf, drop, rg, ovf);
    uint crate = crate_of_node(crates, P.n_crates, leaf, ovf);
    if (crate == NONE) crate = 0u;
    uint sd = scope_def_of(dnode, n_defs, head, crates, P.n_crates, mf_file, mf_decl, P.n_mf, ipar[k], ovf);
    uint module = (sd == NONE) ? NONE : d1[sd].y;
    uint vis = (module == NONE || use_node == NONE) ? PUBLIC : node_vis(a, cinfo, croot, use_node, module, ovf);
    uint lflags = flags_of(head[leaf]);
    bool glob = (lflags & A_F_GLOB) != 0u;
    uint alias = payload[leaf];
    uint flags = (glob ? IMP_GLOB : 0u) | (drop != 0u ? IMP_SELF_IMPORT : 0u);
    if (glob && use_node != NONE && (attr_bits(a, use_node, wk, ovf) & DA_PRELUDE_IMPORT) != 0u) {
        flags |= IMP_PRELUDE;
        atomic_fetch_or_explicit(&explicit_pre[crate], 1u, memory_order_relaxed);
    }
    if (crate != NONE && (crates[crate].w & 3u) == 0u) flags |= IMP_EDITION_2015;
    // Segment words, root tree first.
    uint off = P.n_crates * 4u + s_seg[j];
    if (off + nseg > P.n_crates * 4u + P.imports_cap * 8u) {
        atomic_fetch_or_explicit(&explicit_pre[P.n_crates], 128u, memory_order_relaxed);
        return;
    }
    uint w = 0;
    uint last_sym = NONE;
    if (rg) segw[off + w++] = SEG_ROOT;
    for (uint ci = depth; ci > 0u; ci--) {
        uint t = chain[ci - 1u];
        uint nsegs = tree_segs(a, t, ovf);
        uint c = t + 1u;
        for (uint q = 0; q < nsegs; q++, c += size[c]) {
            if (!rtake(ovf, false)) break;
            if (ci == 1u && q == nsegs - 1u && drop != 0u) continue;
            segw[off + w++] = seg_word(payload, tok_lo, wk, tok_ctx, ctx_crate, P.has_hyg, crate, c);
            last_sym = payload[c];
        }
    }
    uint name = NONE;
    bool gens = false;
    if (!glob) {
        if (alias != NONE) {
            if (alias == SYM_UNDERSCORE) { gens = true; flags |= IMP_UNDERSCORE; } else name = alias;
        } else if (last_sym == NONE || last_sym == SYM_CRATE || last_sym == SYM_SELF_LOWER || last_sym == SYM_SUPER
                   || last_sym == SYM_SELF_UPPER) {
            gens = true;
        } else {
            name = last_sym;
        }
        if (gens) name = P.n_syms + ik;
    }
    // Out of fuel: bit 256 of the overflow word (`res_imp_emit` has no buffer slot left for the status words).
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_or_explicit(&explicit_pre[P.n_crates], 256u, memory_order_relaxed);
    imp0[ik] = uint4(flags, module, vis, name);
    uint ebase = glob ? NONE : s_ent[k];
    imp1[ik] = uint4(off, w, ebase, crate);
    imp2[ik] = uint4(leaf, use_node, 0u, 0u);
    if (!glob) {
        for (uint ns = 0; ns < 3u; ns++) {
            ekey[ebase + ns] = ent_key(module, ns, name, P.sym_bits);
            eval[ebase + ns] = (drop != 0u && ns != NS_TYPE) ? ABSENT : 0u;
            evis[ebase + ns] = vis;
        }
    }
}

// Globs: compact the real glob imports (except prelude globs) and key them by importer module.
kernel void res_glob_flag(
    device const uint4* imp0   [[buffer(0)]],
    device uint*        s_glob [[buffer(1)]],
    constant Params&    P      [[buffer(2)]],
    constant uint&      n      [[buffer(BUF_N)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    uint f = imp0[P.n_crates + j].x;
    s_glob[j] = ((f & IMP_GLOB) != 0u && (f & IMP_PRELUDE) == 0u) ? 1u : 0u;
}

kernel void res_glob_emit(
    device const uint4* imp0   [[buffer(0)]],
    device const uint*  s_glob [[buffer(1)]],
    device ulong*       gkey   [[buffer(2)]],
    device uint*        gval   [[buffer(3)]],
    constant Params&    P      [[buffer(4)]],
    constant uint&      n      [[buffer(BUF_N)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= n) return;
    uint ik = P.n_crates + j;
    uint4 i0 = imp0[ik];
    if ((i0.x & IMP_GLOB) == 0u || (i0.x & IMP_PRELUDE) != 0u) return;
    uint g = s_glob[j];
    gkey[g] = ulong(i0.y);
    gval[g] = ik;
}

// After the sort: glob records, per-container glob ranges, and the glob index of every glob import.
kernel void res_glob_seg(
    device const ulong* gkey      [[buffer(0)]],
    device const uint*  gval      [[buffer(1)]],
    device const uint4* imp0      [[buffer(2)]],
    device uint4*       glob0     [[buffer(3)]],
    device atomic_uint* gseg      [[buffer(4)]],   // uint2 per container, written word by word
    device uint*        gp_of_imp [[buffer(5)]],
    constant uint&      n         [[buffer(BUF_N)]],
    uint g [[thread_position_in_grid]]
) {
    if (g >= n) return;
    uint c = uint(gkey[g]);
    uint ik = gval[g];
    glob0[g] = uint4(c, imp0[ik].z, ik, 0u);
    gp_of_imp[ik] = g;
    if (g == 0u || uint(gkey[g - 1u]) != c) atomic_store_explicit(&gseg[2u * c], g, memory_order_relaxed);
    if (g + 1u == n || uint(gkey[g + 1u]) != c) atomic_store_explicit(&gseg[2u * c + 1u], g + 1u, memory_order_relaxed);
}

kernel void res_zero_u2(
    device uint2*  a [[buffer(0)]],
    device uint2*  b [[buffer(1)]],
    constant uint& n [[buffer(BUF_N)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= n) return;
    a[c] = uint2(0u, 0u);
    b[c] = uint2(0u, 0u);
}
