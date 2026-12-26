// Stage 9, the scope lookups of the body kernel (`bodies.metal`): items and `use`s declared in blocks, the segment
// words of a path node, the per-thread cache of first-segment lookups, and the resolution of a path from its words.
// Twin: `src/twin/scope.rs`.

inline bool is_type_item(uint k) {
    return k == K_STRUCT || k == K_UNION || k == K_ENUM || k == K_TRAIT || k == K_TYPE_ALIAS || k == K_MOD;
}

// The item of the `extern` block `eb` named `name`, in namespace `ns` (`fn`s and `static`s are values, `type`s types).
__attribute__((always_inline)) inline uint foreign_item(
    thread const Arena& a, device const uint4* d0, uint n_defs, uint eb, uint name, uint ns, thread RFuel& ovf
) {
    uint end = eb + a.size[eb];
    uint f = 0u;
    for (uint l = eb + 1u; l < end; l += a.size[l]) {
        if (!rtake(ovf, ++f > FUEL_KIDS)) break;
        if (kind_of(a.head[l]) != K_ITEM_LIST) continue;
        uint lend = l + a.size[l];
        uint fi = 0u;
        for (uint c = l + 1u; c < lend; c += a.size[c]) {
            if (!rtake(ovf, ++fi > FUEL_KIDS)) break;
            uint k = kind_of(a.head[c]);
            bool ok = (ns == NS_VALUE) ? (k == K_FN || k == K_STATIC) : (ns == NS_TYPE && k == K_TYPE_ALIAS);
            if (ok && a.payload[c] == name) {
                uint d = def_of_node0(d0, n_defs, c, ovf);
                if (d != NONE) return res_make(RC_DEF, d);
            }
        }
    }
    return 0u;
}

// Items declared directly in block `blk` named `name`, in namespace `ns`, or an item of an `extern` block declared
// there (`extern "Rust" { fn panic_impl(..) -> !; }` in `core::panicking::panic_fmt`). Twin: `twin::scope`.
__attribute__((always_inline)) inline uint block_item(
    thread const Arena& a, device const uint4* d0, uint n_defs, uint blk, uint name, uint ns, thread RFuel& ovf
) {
    uint end = blk + a.size[blk];
    uint f = 0u;
    for (uint c = blk + 1u; c < end; c += a.size[c]) {
        if (!rtake(ovf, ++f > FUEL_KIDS)) break;
        if (kind_of(a.head[c]) == K_EXTERN_BLOCK) {
            uint r = foreign_item(a, d0, n_defs, c, name, ns, ovf);
            if (r != 0u) return r;
            continue;
        }
        if (a.payload[c] != name) continue;
        uint k = kind_of(a.head[c]);
        bool ok = false;
        if (ns == NS_TYPE) ok = is_type_item(k);
        else if (ns == NS_VALUE) ok = (k == K_FN || k == K_CONST || k == K_STATIC)
            || ((k == K_STRUCT) && (flags_of(a.head[c]) & A_F_NAMED) == 0u);
        if (ok) {
            uint d = def_of_node0(d0, n_defs, c, ovf);
            if (d != NONE) return res_make(RC_DEF, d);
        }
    }
    return 0u;
}

// The crate an `extern crate x [as y];` declared directly in block `blk` binds under `name` (its alias, else its
// crate name) in the type namespace: that crate's root (`self`: the body's crate `cr`). Twin: `twin::scope`.
__attribute__((always_inline)) inline uint block_extern_crate(
    thread const Tab& t, thread const Arena& a, uint blk, uint name, uint cr, thread RFuel& ovf
) {
    uint end = blk + a.size[blk];
    uint f = 0u;
    uint r = 0u;
    bool out = false;
    for (uint c = blk + 1u; c < end && !out; c += a.size[c]) {
        if (!rtake(ovf, ++f > FUEL_KIDS)) break;
        if (kind_of(a.head[c]) != K_EXTERN_CRATE) continue;
        // The alias (a `NAME` child), else the crate's name.
        uint own = a.payload[c];
        uint end2 = c + a.size[c];
        for (uint g = c + 1u; g < end2; g += a.size[g]) {
            if (!rtake(ovf, ++f > FUEL_KIDS)) { out = true; break; }
            if (kind_of(a.head[g]) == K_NAME) own = a.payload[g];
        }
        if (out) break;
        if (own != name) continue;
        uint src = a.payload[c];
        uint target = (src == SYM_SELF_LOWER) ? cr : ext_lookup(t.ext_key, t.ext_val, t.n_ext, cr, src, ovf);
        if (target != NONE) r = res_make(RC_DEF, t.croot_def[target]);
        break;
    }
    return r;
}

// Bitmask of scope items declared directly in an `E_BLOCK` (`block_scope_mask`): lets `scope_first` and
// `resolve_block_use_segs` skip linear child scans for absent item/use kinds.
#define BS_TYPE     1u
#define BS_VAL      2u
#define BS_EXT      4u
#define BS_USE_EXPL 8u
#define BS_USE_GLOB 16u
#define BS_ALL      31u

// Bitmask of scope items/uses declared directly in block `blk` (0 when none).
__attribute__((always_inline)) inline uint block_scope_mask(thread const Arena& a, uint blk, thread RFuel& ovf) {
    uint end = blk + a.size[blk];
    uint f = 0u;
    uint mask = 0u;
    for (uint c = blk + 1u; c < end; c += a.size[c]) {
        if (!rtake(ovf, ++f > FUEL_KIDS)) { mask = BS_ALL; break; }
        uint h = a.head[c];
        uint k = kind_of(h);
        if (k == K_EXTERN_BLOCK) {
            mask |= BS_TYPE | BS_VAL;
        } else if (k == K_EXTERN_CRATE) {
            mask |= BS_EXT;
        } else if (k == K_USE) {
            if ((mask & (BS_USE_EXPL | BS_USE_GLOB)) != (BS_USE_EXPL | BS_USE_GLOB)) {
                uint uend = c + a.size[c];
                uint fi = 0u;
                for (uint lf = c + 1u; lf < uend; lf++) {
                    if (!rtake(ovf, ++fi > FUEL_KIDS)) { mask |= BS_USE_EXPL | BS_USE_GLOB; break; }
                    uint lh = a.head[lf];
                    if (kind_of(lh) != K_USE_TREE) continue;
                    uint fl = flags_of(lh);
                    if ((fl & A_F_GROUP) != 0u) continue;
                    mask |= ((fl & A_F_GLOB) != 0u) ? BS_USE_GLOB : BS_USE_EXPL;
                    if ((mask & (BS_USE_EXPL | BS_USE_GLOB)) == (BS_USE_EXPL | BS_USE_GLOB)) break;
                }
            }
        } else {
            if (is_type_item(k)) mask |= BS_TYPE;
            if (k == K_FN || k == K_CONST || k == K_STATIC
                || (k == K_STRUCT && (flags_of(h) & A_F_NAMED) == 0u)) {
                mask |= BS_VAL;
            }
        }
        if (mask == BS_ALL) break;
    }
    return mask;
}

// The segment words of use-tree leaf `lf` into `sw` (the trees from the root down to it; a trailing `self` of a
// non-glob leaf dropped); returns their number. Twin: `twin::scope::use_words`.
__attribute__((always_inline)) inline uint use_words(
    thread const Tab& t, thread const Arena& a, uint lf, uint cr, device const uint* tok_ctx,
    device const uint* ctx_crate, uint has_hyg, thread uint* sw, thread RFuel& ovf
) {
    uint chain[CHAIN_MAX];
    uint use_node;
    uint depth = tree_chain(a, lf, chain, use_node);
    for (uint q = 0; q < PATH_MAX_SEGS; q++) sw[q] = 0u;
    uint cnt = 0;
    if ((flags_of(a.head[chain[depth - 1u]]) & A_F_GLOBAL) != 0u) sw[cnt++] = SEG_ROOT;
    // At most CHAIN_MAX trees and PATH_MAX_SEGS words.
    for (uint ci = depth; ci > 0u; ci--) {
        uint tn = chain[ci - 1u];
        uint nsg = tree_segs(a, tn, ovf);
        uint s = tn + 1u;
        for (uint q = 0; q < nsg && cnt < PATH_MAX_SEGS; q++, s += a.size[s])
            sw[cnt++] = seg_word(a.payload, a.tok_lo, t.wk, tok_ctx, ctx_crate, has_hyg, cr, s);
    }
    if (cnt >= 2u && sw[cnt - 1u] == SEG_SELF_MOD && (flags_of(a.head[lf]) & A_F_GLOB) == 0u) cnt--;
    return cnt;
}

// Resolves a block `use` path `sw[0..cnt]` (of leaf `skip_lf`) in namespace `ns_last`: a relative first segment may
// name an item, an `extern crate`, or an explicit `use` binding declared in `blocks[0..nb]` (innermost first, up to
// 4 chained `use` hops), else the enclosing def / module scope. Twin: `twin::scope::resolve_block_use_segs`.
__attribute__((noinline)) PathOutF resolve_block_use_segs_ool(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, thread const uint2* blocks,
    uint nb, uint d, uint m, uint cr, thread const uint* sw, uint cnt, uint skip_lf, uint ns_last, uint ed,
    device const uint* tok_ctx, device const uint* ctx_crate, uint has_hyg, RFuel ovf
) {
    uint cur[PATH_MAX_SEGS];
    uint n = (cnt <= PATH_MAX_SEGS) ? cnt : PATH_MAX_SEGS;
    for (uint q = 0u; q < n; q++) cur[q] = sw[q];
    uint cur_nb = nb;
    uint skip = skip_lf;
    bool expanded = false;
    for (uint hop = 0u; hop < 4u; hop++) {
        if (n == 0u || cur[0] >= SEG_SPECIAL) break;
        uint ns0 = (n == 1u) ? ns_last : NS_TYPE;
        uint need_item = (ns0 == NS_TYPE) ? BS_TYPE : BS_VAL;
        uint first = 0u;
        for (uint q = cur_nb; q > 0u && first == 0u; q--) {   // at most BODY_BLOCKS
            uint blk = blocks[q - 1u].x;
            uint bm = blocks[q - 1u].y;
            if ((bm & need_item) != 0u) first = block_item(a, d0, n_defs, blk, cur[0], ns0, ovf);
            if (first == 0u && ns0 == NS_TYPE && (bm & BS_EXT) != 0u) first = block_extern_crate(t, a, blk, cur[0], cr, ovf);
        }
        if (first != 0u) {
            PathOut p = resolve_tail(t, d0, cur, n, 1u, first, NONE, m, ns_last, 0u, ovf);
            if (!expanded || (p.res != 0u && res_class(p.res) != RC_ERR && (p.flags & PF_UNRESOLVED) == 0u))
                return pathf(p, ovf);
            break;
        }
        // Check explicit (non-glob) `use` items in `blocks[0..cur_nb]` binding `cur[0]`, splicing their target words
        // before `cur[1..n]` (`use $crate::proc::overloads; use overloads::regular::Regular;` in `naga`).
        bool found_use = false;
        for (uint q = cur_nb; q > 0u && !found_use; q--) {
            if ((blocks[q - 1u].y & BS_USE_EXPL) == 0u) continue;
            uint blk = blocks[q - 1u].x;
            uint end = blk + a.size[blk];
            uint fo = 0u;
            for (uint c = blk + 1u; c < end && !found_use; c += a.size[c]) {
                if (!rtake(ovf, ++fo > FUEL_KIDS)) break;
                if (kind_of(a.head[c]) != K_USE) continue;
                uint uend = c + a.size[c];
                uint fi = 0u;
                for (uint lf2 = c + 1u; lf2 < uend; lf2++) {
                    if (!rtake(ovf, ++fi > FUEL_KIDS)) break;
                    if (lf2 == skip) continue;
                    if (kind_of(a.head[lf2]) != K_USE_TREE || (flags_of(a.head[lf2]) & (A_F_GROUP | A_F_GLOB)) != 0u)
                        continue;
                    uint alias = a.payload[lf2];
                    if (alias == SYM_UNDERSCORE || (alias != NONE && alias != cur[0])) continue;
                    uint sw2[PATH_MAX_SEGS];
                    uint cnt2 = use_words(t, a, lf2, cr, tok_ctx, ctx_crate, has_hyg, sw2, ovf);
                    if (cnt2 == 0u) continue;
                    uint bound = (alias != NONE) ? alias : sw2[cnt2 - 1u];
                    if (bound != cur[0]) continue;
                    if ((cnt2 == 1u && sw2[0] == cur[0]) || cnt2 + n - 1u > PATH_MAX_SEGS) continue;
                    uint shift = cnt2 - 1u;
                    for (uint j = n; j > 1u; j--) cur[j - 1u + shift] = cur[j - 1u];
                    for (uint j = 0u; j < cnt2; j++) cur[j] = sw2[j];
                    n = cnt2 + n - 1u;
                    cur_nb = q;
                    skip = lf2;
                    expanded = true;
                    found_use = true;
                    break;
                }
            }
        }
        if (!found_use) break;
    }
    PathOut p; p.res = 0u; p.rest = 0u; p.flags = PF_UNRESOLVED;
    if (ed == 0u && n > 0u && cur[0] < SEG_SPECIAL && n < PATH_MAX_SEGS) {
        uint rooted[PATH_MAX_SEGS];
        rooted[0] = SEG_CRATE;
        for (uint q = 0u; q < n; q++) rooted[q + 1u] = cur[q];
        p = resolve_segs(t, a, d0, n_defs, d, m, cr, rooted, n + 1u, ns_last, ed, ovf);
    }
    if (p.res == 0u || res_class(p.res) == RC_ERR || (p.flags & PF_UNRESOLVED) != 0u) {
        p = resolve_segs(t, a, d0, n_defs, d, m, cr, cur, n, ns_last, ed, ovf);
    }
    if (expanded && (p.res == 0u || res_class(p.res) == RC_ERR || (p.flags & PF_UNRESOLVED) != 0u)) {
        if (ed == 0u && cnt > 0u && sw[0] < SEG_SPECIAL && cnt < PATH_MAX_SEGS) {
            uint rooted[PATH_MAX_SEGS];
            rooted[0] = SEG_CRATE;
            for (uint q = 0u; q < cnt; q++) rooted[q + 1u] = sw[q];
            p = resolve_segs(t, a, d0, n_defs, d, m, cr, rooted, cnt + 1u, ns_last, ed, ovf);
        }
        if (p.res == 0u || res_class(p.res) == RC_ERR || (p.flags & PF_UNRESOLVED) != 0u) {
            p = resolve_segs(t, a, d0, n_defs, d, m, cr, sw, cnt, ns_last, ed, ovf);
        }
    }
    return pathf(p, ovf);
}

// `resolve_block_use_segs_ool` with the thread's fuel in and out.
__attribute__((always_inline)) inline PathOut resolve_block_use_segs(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, thread const uint2* blocks,
    uint nb, uint d, uint m, uint cr, thread const uint* sw, uint cnt, uint skip_lf, uint ns_last, uint ed,
    device const uint* tok_ctx, device const uint* ctx_crate, uint has_hyg, thread RFuel& ovf
) {
    PathOutF r = resolve_block_use_segs_ool(t, a, d0, n_defs, blocks, nb, d, m, cr, sw, cnt, skip_lf, ns_last, ed,
                                            tok_ctx, ctx_crate, has_hyg, ovf);
    ovf = r.f;
    return r.o;
}

// What use-tree leaf `lf` of a block imports, resolved in the block's + owner's scope as `block_use` does: a glob's
// container, else the type namespace (traits brought into scope, also as `_`), else the value namespace. Twin:
// `twin::scope::use_leaf_res`.
__attribute__((noinline)) PathOutF use_leaf_res_ool(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, uint lf, thread const uint2* blocks,
    uint nb, uint d, uint m, uint cr, uint ed, device const uint* tok_ctx, device const uint* ctx_crate, uint has_hyg,
    RFuel ovf
) {
    uint sw[PATH_MAX_SEGS];
    uint cnt = use_words(t, a, lf, cr, tok_ctx, ctx_crate, has_hyg, sw, ovf);
    PathOut p;
    if (cnt == 0u) { p.res = 0u; p.rest = 0u; p.flags = PF_UNRESOLVED; return pathf(p, ovf); }
    p = resolve_block_use_segs(t, a, d0, n_defs, blocks, nb, d, m, cr, sw, cnt, lf, NS_TYPE, ed, tok_ctx, ctx_crate,
                               has_hyg, ovf);
    if ((flags_of(a.head[lf]) & A_F_GLOB) != 0u || (p.res != 0u && res_class(p.res) != RC_ERR)) return pathf(p, ovf);
    p = resolve_block_use_segs(t, a, d0, n_defs, blocks, nb, d, m, cr, sw, cnt, lf, NS_VALUE, ed, tok_ctx, ctx_crate,
                               has_hyg, ovf);
    return pathf(p, ovf);
}

// `use_leaf_res_ool` with the thread's fuel in and out.
__attribute__((always_inline)) inline PathOut use_leaf_res(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, uint lf, thread const uint2* blocks,
    uint nb, uint d, uint m, uint cr, uint ed, device const uint* tok_ctx, device const uint* ctx_crate, uint has_hyg,
    thread RFuel& ovf
) {
    PathOutF r = use_leaf_res_ool(t, a, d0, n_defs, lf, blocks, nb, d, m, cr, ed, tok_ctx, ctx_crate, has_hyg, ovf);
    ovf = r.f;
    return r.o;
}

// A resolution and the thread's fuel after it (`block_use_ool`).
struct ResF { uint res; RFuel f; };

inline ResF resf(uint res, RFuel f) {
    ResF r; r.res = res; r.f = f; return r;
}

// `use` items of block `blocks[nb - 1]`: the leaf that binds `name`, resolved in `blocks[0..nb]` + the owner's scope.
// 0 if none. With `glob`, the glob leaves instead (`use super::*;` or `use LocalEnum::*;` in a body): `name` looked up
// in the container their path names (a block's explicit names come first, then its globs, then the blocks around).
// Twin: `twin::scope::block_use`.
__attribute__((noinline)) ResF block_use_ool(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, thread const uint2* blocks, uint nb,
    uint name, uint ns, bool glob, uint d, uint m, uint cr, uint ed, device const uint* tok_ctx,
    device const uint* ctx_crate, uint has_hyg, RFuel ovf
) {
    if (nb == 0u) return resf(0u, ovf);
    uint blk = blocks[nb - 1u].x;
    uint want = glob ? A_F_GLOB : 0u;
    uint end = blk + a.size[blk];
    uint fo = 0u;
    for (uint c = blk + 1u; c < end; c += a.size[c]) {
        if (!rtake(ovf, ++fo > FUEL_KIDS)) break;
        if (kind_of(a.head[c]) != K_USE) continue;
        uint uend = c + a.size[c];
        uint fi = 0u;
        for (uint lf = c + 1u; lf < uend; lf++) {
            if (!rtake(ovf, ++fi > FUEL_KIDS)) break;
            if (kind_of(a.head[lf]) != K_USE_TREE || (flags_of(a.head[lf]) & (A_F_GROUP | A_F_GLOB)) != want) continue;
            uint sw[PATH_MAX_SEGS];
            uint cnt = use_words(t, a, lf, cr, tok_ctx, ctx_crate, has_hyg, sw, ovf);
            if (cnt == 0u) continue;
            if (glob) {
                PathOut g = resolve_block_use_segs(t, a, d0, n_defs, blocks, nb, d, m, cr, sw, cnt, lf, NS_TYPE, ed,
                                                   tok_ctx, ctx_crate, has_hyg, ovf);
                if (g.rest != 0u || res_class(g.res) != RC_DEF) continue;
                uint cont = t.d1[res_payload(g.res)].y;
                if (cont == NONE) continue;
                Look l = look_in(t, cont, ns, name, NONE, uint3(NONE, NONE, NONE), m, ovf);
                if (l.status == LK_FOUND && l.res != 0u && l.res != ABSENT && res_class(l.res) != RC_ERR
                    && vis_accessible(t.cinfo, l.vis, m, ovf))
                    return resf(l.res, ovf);
                continue;
            }
            uint alias = a.payload[lf];
            uint bound = (alias != NONE) ? alias : sw[cnt - 1u];
            if (bound != name || alias == SYM_UNDERSCORE) continue;
            PathOut o = resolve_block_use_segs(t, a, d0, n_defs, blocks, nb, d, m, cr, sw, cnt, lf, ns, ed, tok_ctx,
                                               ctx_crate, has_hyg, ovf);
            if (o.res != 0u && res_class(o.res) != RC_ERR) return resf(o.res, ovf);
        }
    }
    return resf(0u, ovf);
}

// `block_use_ool` with the thread's fuel in and out.
__attribute__((always_inline)) inline uint block_use(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, thread const uint2* blocks, uint nb,
    uint name, uint ns, bool glob, uint d, uint m, uint cr, uint ed, device const uint* tok_ctx,
    device const uint* ctx_crate, uint has_hyg, thread RFuel& ovf
) {
    ResF r = block_use_ool(t, a, d0, n_defs, blocks, nb, name, ns, glob, d, m, cr, ed, tok_ctx, ctx_crate, has_hyg,
                           ovf);
    ovf = r.f;
    return r.res;
}

// Segment words and namespace of a path node.
struct Words {
    uint sw[PATH_MAX_SEGS];
    uint cnt;
    uint ns_last;
    bool qself;
    uint nt;
    bool may_be_const;
    bool pbc;   // an identifier pattern that may name a constant (no `ref`, `mut` or `@`)
};

// The segment words of record node `i` (of kind `k`) in crate `cr`. Inline: it writes the caller's `Words`.
__attribute__((always_inline)) inline void node_words(
    thread const Tab& t, thread const Arena& a, uint i, uint k, uint cr, device const uint* tok_ctx,
    device const uint* ctx_crate, uint hy, thread Words& wd, thread RFuel& ovf
) {
    for (uint q = 0; q < PATH_MAX_SEGS; q++) wd.sw[q] = 0u;
    wd.cnt = 0; wd.ns_last = NS_VALUE; wd.qself = false; wd.nt = 0; wd.may_be_const = false; wd.pbc = false;
    uint fl = flags_of(a.head[i]);
    if (k == K_PAT_IDENT || k == K_PAT_FIELD || k == K_E_FIELD_INIT) {
        wd.sw[0] = a.payload[i];
        wd.cnt = 1;
        wd.pbc = (k == K_PAT_IDENT) && (fl & (A_F_PAT_REF | A_F_PAT_MUT | A_F_HAS_SUB)) == 0u;
        return;
    }
    bool global = (fl & A_F_GLOBAL) != 0u;
    if (global) { wd.sw[0] = SEG_ROOT; wd.cnt = 1; }
    uint e2 = i + a.size[i];
    uint f = 0u;
    for (uint c = i + 1u; c < e2; c += a.size[c]) {
        if (!rtake(ovf, ++f > FUEL_KIDS)) break;
        if (kind_of(a.head[c]) == K_PATH_SEG && wd.cnt < PATH_MAX_SEGS)
            wd.sw[wd.cnt++] = seg_word(a.payload, a.tok_lo, t.wk, tok_ctx, ctx_crate, hy, cr, c);
    }
    wd.qself = (k == K_TY_PATH || k == K_E_PATH || k == K_PAT_PATH) && (fl & A_F_QSELF) != 0u;
    wd.nt = a.payload[i];
    wd.may_be_const = !wd.qself && may_be_const(a, i, wd.cnt);
    if (wd.qself && global) wd.nt += 1u;
    if (k == K_TY_PATH || k == K_TRAIT_BOUND) wd.ns_last = NS_TYPE;
    // A struct literal's or pattern's path (its first child) names a type; a path after it is the `..base` value.
    uint p = a.parent[i];
    uint pk = kind_of(a.head[p]);
    bool first = p + 1u == i;
    if ((k == K_E_PATH && pk == K_E_STRUCT && first) || (k == K_PAT_PATH && pk == K_PAT_STRUCT)) wd.ns_last = NS_TYPE;
}

// A body thread's cache of first-segment lookups outside the locals, direct-mapped. The lookup past the locals (block
// items and `use`s, the generics of the def in scope, the module scope) is a function of the name, the namespaces, that
// def and the innermost block with items (whose ancestors with items are the rest of the stack); module and crate are
// the body's.
#define NAME_CACHE 16u
struct NameCache {
    uint4 key[NAME_CACHE];
    uint2 val[NAME_CACHE];
};

// Block items and `use`s (innermost first), then `first_named` in the same namespace: the
// lookup of `scope_first` past its cache, out of line. Returns what it found and the flags it adds.
__attribute__((noinline)) FirstF scope_first_ool(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, thread const uint2* blocks, uint nb,
    uint d, uint dd, uint m, uint cr, uint ed, device const uint* tok_ctx, device const uint* ctx_crate, uint hy,
    uint w0, uint ns0, RFuel ovf
) {
    uint need_item = (ns0 == NS_TYPE) ? BS_TYPE : BS_VAL;
    uint first = 0u;
    uint fl = 0u;
    uint x = dd;
    uint f = 0u;
    for (uint r = nb; r > 0u && first == 0u; r--) {   // at most BODY_BLOCKS
        uint blk = blocks[r - 1u].x;
        while (first == 0u && x != NONE && d0[x].x > blk) {
            if (!rtake(ovf, ++f > FUEL_DEFS)) { x = NONE; break; }
            uint k = def_kind_of(d0[x]);
            if (k == DK_MOD) { x = NONE; break; }
            if (has_generics(k)) first = generics_lookup(a, d0, n_defs, x, ns0, w0, ovf);
            x = d0[x].w;
        }
        if (first != 0u) break;
        uint bm = blocks[r - 1u].y;
        if ((bm & need_item) != 0u) first = block_item(a, d0, n_defs, blk, w0, ns0, ovf);
        if (first == 0u && ns0 == NS_TYPE && (bm & BS_EXT) != 0u) first = block_extern_crate(t, a, blk, w0, cr, ovf);
        if (first == 0u && (bm & BS_USE_EXPL) != 0u)
            first = block_use(t, a, d0, n_defs, blocks, r, w0, ns0, false, d, m, cr, ed, tok_ctx, ctx_crate, hy, ovf);
        if (first == 0u && (bm & BS_USE_GLOB) != 0u)
            first = block_use(t, a, d0, n_defs, blocks, r, w0, ns0, true, d, m, cr, ed, tok_ctx, ctx_crate, hy, ovf);
    }
    if (first == 0u) first = first_named(t, a, d0, n_defs, x, m, cr, w0, ns0, fl, ovf);
    return firstf(first, fl, ovf);
}

// `scope_first_ool` through the cache. Inline: it writes the caller's cache.
__attribute__((always_inline)) inline uint scope_first(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, thread NameCache& nc,
    thread const uint2* blocks, uint nb, uint d, uint dd, uint m, uint cr, uint ed, device const uint* tok_ctx,
    device const uint* ctx_crate, uint hy, uint w0, uint ns0, thread uint& flags, thread RFuel& ovf
) {
    uint top = (nb > 0u) ? blocks[nb - 1u].x : NONE;
    uint slot = (w0 ^ ns0 ^ (dd * 7u) ^ (top * 13u)) & (NAME_CACHE - 1u);
    if (all(nc.key[slot] == uint4(w0, ns0, dd, top))) {
        flags |= nc.val[slot].y;
        return nc.val[slot].x;
    }
    FirstF r = scope_first_ool(t, a, d0, n_defs, blocks, nb, d, dd, m, cr, ed, tok_ctx, ctx_crate, hy, w0, ns0, ovf);
    ovf = r.f;
    nc.key[slot] = uint4(w0, ns0, dd, top);
    nc.val[slot] = uint2(r.res, r.flags);
    flags |= r.flags;
    return r.res;
}

// A path from its words; `first` is what the locals gave its first segment (0: nothing). Then the block items and
// `use`s (innermost first), the generics of `dd` and the module scope, and the rest of the path. Inline: it writes the
// caller's cache (`scope_first`).
__attribute__((always_inline)) inline PathOut resolve_words(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, thread const Words& wd,
    uint first, thread NameCache& nc, thread const uint2* blocks, uint nb, uint d, uint dd, uint m, uint cr, uint ed,
    device const uint* tok_ctx, device const uint* ctx_crate, uint hy, thread RFuel& ovf
) {
    PathOut o; o.res = 0u; o.rest = 0u; o.flags = 0u;
    uint n = wd.cnt;
    uint w0 = (wd.cnt > 0u) ? wd.sw[0] : NONE;
    if (!wd.qself && wd.cnt > 0u && w0 < SEG_SPECIAL) {
        uint ns0 = (wd.cnt == 1u) ? wd.ns_last : NS_TYPE;
        if (first == 0u)
            first = scope_first(t, a, d0, n_defs, nc, blocks, nb, d, dd, m, cr, ed, tok_ctx, ctx_crate, hy, w0, ns0,
                                o.flags, ovf);
        if (first == 0u && wd.may_be_const)
            first = scope_first(t, a, d0, n_defs, nc, blocks, nb, d, dd, m, cr, ed, tok_ctx, ctx_crate, hy, w0, NS_VALUE,
                                o.flags, ovf);
        if (first == 0u) { o.res = res_make(RC_ERR, 0u); o.flags |= PF_UNRESOLVED; o.rest = n; return o; }
        return resolve_tail(t, d0, wd.sw, n, 1u, first, NONE, m, wd.ns_last, o.flags, ovf);
    }
    if (wd.qself && nb > 0u && wd.nt != 0u && wd.nt <= n && w0 < SEG_SPECIAL) {
        // The trait path of `<T as Trait>::Name` sees the items and `use`s of the blocks too (`use core::ptr::Pointee;`
        // before `size_of::<<T as Pointee>::Metadata>()` in core_simd's `cast`).
        uint f = scope_first(t, a, d0, n_defs, nc, blocks, nb, d, dd, m, cr, ed, tok_ctx, ctx_crate, hy, w0, NS_TYPE,
                             o.flags, ovf);
        if (f != 0u) {
            PathOut tp = resolve_tail(t, d0, wd.sw, wd.nt, 1u, f, NONE, m, NS_TYPE, o.flags, ovf);
            return qself_finish(t, tp, wd.sw, n, wd.nt, wd.ns_last, m, ovf);
        }
    }
    if (wd.qself) return resolve_qself(t, a, d0, n_defs, dd, m, cr, wd.sw, n, wd.nt, wd.ns_last, ed, ovf);
    if (wd.cnt > 0u) return resolve_segs(t, a, d0, n_defs, dd, m, cr, wd.sw, n, wd.ns_last, ed, ovf);
    o.res = res_make(RC_ERR, 0u);
    o.flags = PF_UNRESOLVED;
    return o;
}
