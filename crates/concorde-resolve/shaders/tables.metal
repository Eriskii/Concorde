// Shared structures and helpers of the table-building and lookup kernels (defs, entries, imports, paths).

struct Params {
    uint n_crates;
    uint n_ext;
    uint n_mf;
    uint has_dead;
    uint sym_bits;      // bits of the name field of an entry key
    uint n_syms;        // distinct symbols; ids >= n_syms are gensyms for `as _` imports
    uint items_cap;
    uint defs_cap;
    uint imports_cap;
    uint entries_cap;
    uint conts_cap;
    uint has_hyg;
    uint n_defs;        // body resolution: the number of defs
    uint locals_cap;    // body resolution: locals per body
    uint n_bodies;      // body resolution: the number of bodies
    uint out_cap;       // body resolution: path records before the status records
    uint n_ctx;         // body resolution: contexts, when ctx_crate[n_ctx + c] is the def-site table (`Hygiene`)
    uint pool;          // the word of the tables' status buffer that holds the command buffer's pool (ST_POOL0..)
    uint wide;          // 1: the kernels that have one take their wide cap (RES_WIDE_*, `RCAP`)
    uint part;          // a dispatch cut into `parts` parts (0 or 1: one) takes part `part` of its threads
    uint parts;
    uint dyn_cap;       // rows of the table of the crate roots' `extern crate` items (`dyn_ext`)
};

// The cap of kernel X under the parameters P: its wide cap in a wide run.
#define RCAP(P, X) ((P).wide != 0u ? RES_WIDE_##X : RES_CAP_##X)

// The threads of part `part` of `parts` (0 or 1: one part) of a dispatch over `n` items, in equal shares: `lo..hi`.
inline uint2 part_range(uint n, uint part, uint parts) {
    uint k = max(parts, 1u);
    uint r = (n + k - 1u) / k;
    uint lo = min(part * r, n);
    return uint2(lo, min(lo + r, n));
}

// iflags bits of an item.
#define IF_DEF 1u
#define IF_IMP 2u
#define IF_GLOB 4u
#define IF_CONT 8u
#define IF_CTX_SHIFT 4u      // 0 none, 1 module level, 2 trait item, 3 enum variant
#define IF_NENT_SHIFT 6u     // number of name table entries the item itself creates (0..3)
#define IF_ROOT 256u
#define IF_CTOR 512u

struct Arena {
    device const uint* head;
    device const uint* parent;
    device const uint* size;
    device const uint* tok_lo;
    device const uint* payload;
};

// Nearest ancestor of node `i` that is a def (not FILE) or a FILE; NONE if there is none.
__attribute__((always_inline)) inline uint def_ancestor(thread const Arena& a, uint i, thread RFuel& ovf) {
    uint p = a.parent[i];
    for (uint f = 0u; p != NONE; f++) {
        if (!rtake(ovf, f >= FUEL_UP)) return NONE;
        uint k = kind_of(a.head[p]);
        if (k == K_FILE || is_def_kind(k)) return p;
        p = a.parent[p];
    }
    return NONE;
}

// Leading ATTR children of node `i` summarised as DA_* bits.
__attribute__((always_inline)) inline uint attr_bits(thread const Arena& a, uint i, device const uint* wk, thread RFuel& ovf) {
    uint end = i + a.size[i];
    uint c = i + 1;
    uint bits = 0;
    for (uint f = 0u; c < end && kind_of(a.head[c]) == K_ATTR; f++) {
        if (!rtake(ovf, f >= FUEL_KIDS)) break;
        uint s = a.payload[c];
        if (s != NONE) {
            if (s == wk[WK_MACRO_EXPORT]) bits |= DA_MACRO_EXPORT;
            if (s == wk[WK_MACRO_USE]) bits |= DA_MACRO_USE;
            if (s == wk[WK_PRELUDE_IMPORT]) bits |= DA_PRELUDE_IMPORT;
            if (s == wk[WK_NON_EXHAUSTIVE]) bits |= DA_NON_EXHAUSTIVE;
            if (s == wk[WK_NO_IMPLICIT_PRELUDE]) bits |= DA_NO_IMPLICIT_PRELUDE;
            if (s == wk[WK_BUILTIN_MACRO]) bits |= DA_BUILTIN_MACRO;
        }
        c += a.size[c];
    }
    return bits;
}

// First child of `i` with kind `k`: looks at the first 16 children that are not attributes (items can carry dozens
// of attributes, which come first); NONE if absent.
__attribute__((always_inline)) inline uint find_child(thread const Arena& a, uint i, uint k, thread RFuel& ovf) {
    uint end = i + a.size[i];
    uint c = i + 1;
    uint seen = 0;
    for (uint f = 0u; c < end && seen < 16u; f++) {
        if (!rtake(ovf, f >= FUEL_KIDS)) return NONE;
        uint ck = kind_of(a.head[c]);
        if (ck == k) return c;
        if (ck != K_ATTR) seen++;
        c += a.size[c];
    }
    return NONE;
}

// ---- def table ------------------------------------------------------------------------------------------------

// d0[d] = (node, kind | attrs << 8, name, parent def), d1[d] = (module, vis, cidx, crate).
inline uint def_kind_of(uint4 d0) { return d0.y & 0xFFu; }
inline uint def_attrs_of(uint4 d0) { return (d0.y >> 8) & 0xFFu; }

// DefId of the def whose node is `node` (node must be a def node), by binary search over the def nodes.
__attribute__((always_inline)) inline uint def_of_node(device const uint* dnode, uint n_defs, uint node, thread RFuel& ovf) {
    uint j = lower_bound_u32(dnode, n_defs, node, ovf);
    return (j < n_defs && dnode[j] == node) ? j : NONE;
}

__attribute__((always_inline)) inline uint crate_of_node(device const uint4* crates, uint n_crates, uint node, thread RFuel& ovf) {
    uint lo = 0u, hi = n_crates;
    for (uint f = 0u; f < BIN_STEPS && lo < hi; f++) {
        if (!rtake(ovf, false)) break;
        uint mid = (lo + hi) >> 1;
        if (node >= crates[mid].z) lo = mid + 1u; else hi = mid;
    }
    return (lo < n_crates && node >= crates[lo].y && node < crates[lo].z) ? lo : NONE;
}

// ---- containers and visibility ---------------------------------------------------------------------------------

// cinfo[c] = (def, module parent (NONE for roots and non-modules), kind, crate).
struct BoolF { bool ok; RFuel f; };

__attribute__((noinline)) BoolF is_ancestor_or_self_ool(device const uint4* cinfo, uint anc, uint c, RFuel ovf) {
    BoolF r; r.ok = false;
    for (uint f = 0u; c != NONE; f++) {
        if (!rtake(ovf, f >= FUEL_CONTS)) { r.f = ovf; return r; }
        if (c == anc) { r.ok = true; r.f = ovf; return r; }
        c = cinfo[c].y;
    }
    r.f = ovf;
    return r;
}

__attribute__((always_inline)) inline bool is_ancestor_or_self(device const uint4* cinfo, uint anc, uint c, thread RFuel& ovf) {
    BoolF r = is_ancestor_or_self_ool(cinfo, anc, c, ovf);
    ovf = r.f;
    return r.ok;
}

__attribute__((always_inline)) inline bool vis_accessible(device const uint4* cinfo, uint vis, uint from, thread RFuel& ovf) {
    return vis == PUBLIC || is_ancestor_or_self(cinfo, vis, from, ovf);
}

// `a` is at least as visible as `b`.
__attribute__((always_inline)) inline bool vis_ge(device const uint4* cinfo, uint a, uint b, thread RFuel& ovf) {
    return a == PUBLIC || (b != PUBLIC && is_ancestor_or_self(cinfo, a, b, ovf));
}

// Visibility of a binding `a` re-exported with visibility `b` (rustc: if a >= b then b else a).
__attribute__((always_inline)) inline uint vis_min(device const uint4* cinfo, uint a, uint b, thread RFuel& ovf) {
    return vis_ge(cinfo, a, b, ovf) ? b : a;
}

__attribute__((always_inline)) inline uint ancestor_module(device const uint4* cinfo, uint m, uint steps, thread RFuel& ovf) {
    while (steps > 0u && m != NONE) {
        if (!rtake(ovf, false)) break;
        m = cinfo[m].y;
        steps--;
    }
    return m;
}

// Visibility written on item node `node`, which is declared in module `module`.
__attribute__((always_inline)) inline uint node_vis(
    thread const Arena& a, device const uint4* cinfo, device const uint* croot, uint node, uint module,
    thread RFuel& ovf
) {
    if (module == NONE) return PUBLIC;
    uint v = flags_of(a.head[node]) & A_VIS_MASK;
    switch (v) {
        case A_VIS_PUB: return PUBLIC;
        case A_VIS_CRATE: return croot[cinfo[module].w];
        case A_VIS_SELF: return module;
        case A_VIS_SUPER: { uint p = cinfo[module].y; return (p == NONE) ? module : p; }
        case A_VIS_IN: {
            uint vp = find_child(a, node, K_VIS_PATH, ovf);
            if (vp == NONE) return module;
            uint end = vp + a.size[vp];
            uint root = croot[cinfo[module].w];
            uint nseg = 0;
            for (uint c = vp + 1; c < end; c += a.size[c]) {
                if (!rtake(ovf, nseg >= FUEL_KIDS)) return module;
                nseg++;
            }
            if (nseg == 0u) return module;
            uint s0 = a.payload[vp + 1];
            uint S = root, skip = 0;
            if (s0 == SYM_CRATE) { S = root; skip = 1; }
            else if (s0 == SYM_SELF_LOWER) { S = module; skip = 1; }
            else if (s0 == SYM_SUPER) {
                S = module;
                for (uint c = vp + 1; c < end && a.payload[c] == SYM_SUPER; c += a.size[c]) {
                    if (!rtake(ovf, skip >= FUEL_KIDS)) return module;
                    uint p = cinfo[S].y;
                    S = (p == NONE) ? S : p;
                    skip++;
                }
            }
            uint k = nseg - skip;
            uint m = 0, c3 = module;
            while (c3 != NONE && c3 != S) {
                if (!rtake(ovf, m >= FUEL_CONTS)) return module;
                c3 = cinfo[c3].y;
                m++;
            }
            if (c3 != S) return module;
            return ancestor_module(cinfo, module, m >= k ? m - k : 0u, ovf);
        }
        default: return module;
    }
}


// ---- entry keys ------------------------------------------------------------------------------------------------

inline ulong ent_key(uint cidx, uint ns, uint name, uint sb) {
    return (ulong(cidx) << (sb + 2u)) | (ulong(ns) << sb) | ulong(name);
}

// extern prelude lookup: (crate << 32 | name) in the ascending table.
__attribute__((always_inline)) inline uint ext_lookup(
    device const ulong* ext_key, device const uint* ext_val, uint n_ext, uint crate, uint name, thread RFuel& ovf
) {
    ulong key = (ulong(crate) << 32) | ulong(name);
    uint lo = 0, hi = n_ext;
    for (uint f = 0u; f < BIN_STEPS && lo < hi; f++) {
        if (!rtake(ovf, false)) break;
        uint mid = (lo + hi) >> 1;
        if (ext_key[mid] < key) lo = mid + 1; else hi = mid;
    }
    return (lo < n_ext && ext_key[lo] == key) ? ext_val[lo] : NONE;
}


// DefId of the module whose items contain item node `pn` (a FILE or MOD node found by `def_ancestor`).
__attribute__((always_inline)) inline uint scope_def_of(
    device const uint* dnode, uint n_defs, device const uint* head, device const uint4* crates, uint n_crates,
    device const uint* mf_file, device const uint* mf_decl, uint n_mf, uint pn, thread RFuel& ovf
) {
    if (pn == NONE) return NONE;
    if (kind_of(head[pn]) == K_FILE) {
        uint c = crate_of_node(crates, n_crates, pn, ovf);
        if (c != NONE && crates[c].x == pn) return def_of_node(dnode, n_defs, pn, ovf);
        uint j = lower_bound_u32(mf_file, n_mf, pn, ovf);
        return (j < n_mf && mf_file[j] == pn) ? def_of_node(dnode, n_defs, mf_decl[j], ovf) : NONE;
    }
    return def_of_node(dnode, n_defs, pn, ovf);
}

// A path segment node as a segment word (specials for crate, self, super, Self and `$crate`).
inline uint seg_word(
    device const uint* payload, device const uint* tok_lo, device const uint* wk, device const uint* tok_ctx,
    device const uint* ctx_crate, uint has_hyg, uint own_crate, uint seg_node
) {
    uint s = payload[seg_node];
    if (s == SYM_CRATE) return SEG_CRATE;
    if (s == SYM_SELF_LOWER) return SEG_SELF_MOD;
    if (s == SYM_SUPER) return SEG_SUPER;
    if (s == SYM_SELF_UPPER) return SEG_SELF_TY;
    if (s == wk[WK_DOLLAR_CRATE]) {
        uint k = own_crate;
        if (has_hyg != 0u) { uint cc = ctx_crate[tok_ctx[tok_lo[seg_node]]]; if (cc != NONE) k = cc; }
        return SEG_DOLLAR | k;
    }
    return s;
}


// DefId of the def whose node is `node`, by binary search over the def table itself (when the node list is not at hand).
__attribute__((always_inline)) inline uint def_of_node0(device const uint4* d0, uint n_defs, uint node, thread RFuel& ovf) {
    uint lo = 0, hi = n_defs;
    for (uint f = 0u; f < BIN_STEPS && lo < hi; f++) {
        if (!rtake(ovf, false)) break;
        uint mid = (lo + hi) >> 1;
        if (d0[mid].x < node) lo = mid + 1; else hi = mid;
    }
    return (lo < n_defs && d0[lo].x == node) ? lo : NONE;
}

// ---- use trees ------------------------------------------------------------------------------------------------

__attribute__((always_inline)) inline uint tree_segs(thread const Arena& a, uint t, thread RFuel& ovf) {
    uint end = t + a.size[t];
    uint c = t + 1;
    uint n = 0;
    while (c < end && kind_of(a.head[c]) == K_PATH_SEG) {
        if (!rtake(ovf, n >= FUEL_KIDS)) break;
        n++;
        c += a.size[c];
    }
    return n;
}

#define CHAIN_MAX 16u

// The use trees from `leaf` up to the root tree (at most CHAIN_MAX); returns their number. `use_node` receives the USE
// item.
__attribute__((always_inline)) inline uint tree_chain(thread const Arena& a, uint leaf, thread uint* chain, thread uint& use_node) {
    uint n = 0;
    uint t = leaf;
    use_node = NONE;
    while (n < CHAIN_MAX) {
        chain[n++] = t;
        uint p = a.parent[t];
        if (p == NONE) break;
        if (kind_of(a.head[p]) == K_USE_TREE) { t = p; continue; }
        if (kind_of(a.head[p]) == K_USE) use_node = p;
        break;
    }
    return n;
}

