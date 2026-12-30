// Stage 8: paths in item headers (types in signatures, trait references in impls and bounds, ...). One thread per
// path node. Runs after the import fixpoint, so every lookup is determined.
//
// The first segment is looked up lexically: `Self`, then the generic parameters of the enclosing items (innermost
// first), then the module (explicit names, globs), the extern prelude, the std prelude and the primitive types.
// Later segments walk modules, enums and traits. A segment that leads out of those (a struct, an alias, a type
// parameter, `Self`, a primitive, or a name missing from an enum) ends the walk with the remaining segments counted:
// they are resolved later, type-relative (`T::Item`, `Vec::new`, `Self::Output`, `<T as Trait>::Name`).

#define PATH_MAX_SEGS 16u

struct PathOut { uint res; uint rest; uint flags; };

// A path's resolution and the thread's fuel after it: what the out-of-line path functions return (`common.metal`).
struct PathOutF { PathOut o; RFuel f; };

inline PathOutF pathf(PathOut o, RFuel f) {
    PathOutF r; r.o = o; r.f = f; return r;
}

// A first segment's resolution, the path flags it adds and the thread's fuel after it (`first_named_ool`).
struct FirstF { uint res; uint flags; RFuel f; };

inline FirstF firstf(uint res, uint flags, RFuel f) {
    FirstF r; r.res = res; r.flags = flags; r.f = f; return r;
}

// Generic parameter `name` of def `def` in namespace `ns`, as a Res, or 0.
__attribute__((always_inline)) inline uint generics_lookup(
    thread const Arena& a, device const uint4* d0, uint n_defs, uint def, uint ns, uint name, thread RFuel& ovf
) {
    uint g = find_child(a, d0[def].x, K_GENERICS, ovf);
    if (g == NONE) return 0u;
    uint end = g + a.size[g];
    uint f = 0u;
    for (uint c = g + 1u; c < end; c += a.size[c]) {
        if (!rtake(ovf, ++f > FUEL_KIDS)) break;
        uint k = kind_of(a.head[c]);
        if (((k == K_TYPE_PARAM && ns == NS_TYPE) || (k == K_CONST_PARAM && ns == NS_VALUE)) && a.payload[c] == name) {
            uint d = def_of_node0(d0, n_defs, c, ovf);
            if (d != NONE) return res_make(RC_DEF, d);
        }
    }
    return 0u;
}

inline bool has_generics(uint dk) {
    switch (dk) {
        case DK_FN: case DK_ASSOC_FN: case DK_STRUCT: case DK_UNION: case DK_ENUM: case DK_TRAIT: case DK_TRAIT_ALIAS:
        case DK_TY_ALIAS: case DK_ASSOC_TY: case DK_IMPL: case DK_CONST: case DK_ASSOC_CONST:
            return true;
        default:
            return false;
    }
}

// `Self` for a path written inside def `d`.
__attribute__((always_inline)) inline uint self_res(device const uint4* d0, uint d, thread RFuel& ovf) {
    uint x = d;
    uint f = 0u;
    while (x != NONE) {
        if (!rtake(ovf, ++f > FUEL_DEFS)) return 0u;
        uint k = def_kind_of(d0[x]);
        if (k == DK_MOD) return 0u;
        if (k == DK_IMPL || k == DK_STRUCT || k == DK_ENUM || k == DK_UNION) return res_make(RC_SELF_TY_ALIAS, x);
        if (k == DK_TRAIT || k == DK_TRAIT_ALIAS) return res_make(RC_SELF_TY_PARAM, x);
        x = d0[x].w;
    }
    return 0u;
}

// The first segment `w` of a path written in def `d` (module m, crate cr): generic parameters of the enclosing items,
// then the module scope in the same namespace. 0 if nothing is found.
__attribute__((noinline)) FirstF first_named_ool(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, uint d, uint m, uint cr, uint w,
    uint ns0, RFuel ovf
) {
    uint flags = 0u;
    uint3 none3 = uint3(NONE, NONE, NONE);
    uint res = 0u;
    uint x = d;
    uint f = 0u;
    while (res == 0u && x != NONE) {
        if (!rtake(ovf, ++f > FUEL_DEFS)) break;
        uint k = def_kind_of(d0[x]);
        if (k == DK_MOD) break;
        if (has_generics(k)) {
            res = generics_lookup(a, d0, n_defs, x, ns0, w, ovf);
        }
        x = d0[x].w;
    }
    if (res == 0u) {
        Look r = lex_lookup(t, m, cr, ns0, w, NONE, none3, ovf);
        if (r.status == LK_FOUND) { res = r.res; if ((r.flags & 1u) != 0u) flags |= PF_AMBIGUOUS; }
    }
    return firstf(res, flags, ovf);
}

// `first_named_ool` with the thread's fuel in and out; the flags it finds are added to `flags`.
__attribute__((always_inline)) inline uint first_named(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, uint d, uint m, uint cr, uint w,
    uint ns0, thread uint& flags, thread RFuel& ovf
) {
    FirstF r = first_named_ool(t, a, d0, n_defs, d, m, cr, w, ns0, ovf);
    ovf = r.f;
    flags |= r.flags;
    return r.res;
}

// Continues a path whose first `i` segments gave `res` (and the container `cur`, or NONE to take it from `res`):
// module / enum / trait lookups for the rest (at most PATH_MAX_SEGS), type-relative remainders, the primitive-type
// rule.
__attribute__((noinline)) PathOutF resolve_tail_ool(
    thread const Tab& t, device const uint4* d0, thread const uint* sw, uint n, uint i, uint res, uint cur, uint m,
    uint ns_last, uint flags, RFuel ovf
) {
    PathOut o; o.res = 0u; o.rest = 0u; o.flags = flags;
    uint3 none3 = uint3(NONE, NONE, NONE);
    if (cur == NONE && res_class(res) == RC_DEF) cur = t.d1[res_payload(res)].y;
    while (i < n) {
        if (cur == NONE) { o.rest = n - i; break; }
        uint wi = sw[i];
        if (wi >= SEG_SPECIAL) { res = res_make(RC_ERR, 0u); o.flags |= PF_UNRESOLVED; o.rest = n - i; break; }
        uint ns_i = (i == n - 1u) ? ns_last : NS_TYPE;
        Look r = look_in(t, cur, ns_i, wi, NONE, none3, m, ovf);
        if (r.status != LK_FOUND) {
            if (t.cinfo[cur].z == DK_ENUM) { o.rest = n - i; break; }   // inherent item of an enum: type-relative
            res = res_make(RC_ERR, 0u);
            o.flags |= PF_UNRESOLVED;
            o.rest = n - i;
            break;
        }
        if (!vis_accessible(t.cinfo, r.vis, m, ovf)) o.flags |= PF_PRIVATE;
        if ((r.flags & 1u) != 0u) o.flags |= PF_AMBIGUOUS;
        res = r.res;
        cur = (res_class(res) == RC_DEF) ? t.d1[res_payload(res)].y : NONE;
        i++;
    }
    // rustc's primitive fallback (`resolve_qpath`): a path to a module in type position, or a failed path in type
    // position or of several segments, whose first segment is a primitive type's name is that primitive (`use
    // crate::str;` does not hide `str`; `char::is_whitespace` with core's module `char` in scope).
    bool to_mod = o.rest == 0u && res_class(res) == RC_DEF && def_kind_of(d0[res_payload(res)]) == DK_MOD;
    bool failed = (o.flags & PF_UNRESOLVED) != 0u;
    if (sw[0] < SEG_SPECIAL && ((to_mod && ns_last == NS_TYPE) || (failed && (ns_last == NS_TYPE || n > 1u)))) {
        uint pr = prim_of(t, sw[0]);
        if (pr != 0u) { res = pr; o.rest = n - 1u; o.flags &= ~PF_UNRESOLVED; }
    }
    o.res = res;
    return pathf(o, ovf);
}

// `resolve_tail_ool` with the thread's fuel in and out.
__attribute__((always_inline)) inline PathOut resolve_tail(
    thread const Tab& t, device const uint4* d0, thread const uint* sw, uint n, uint i, uint res, uint cur, uint m,
    uint ns_last, uint flags, thread RFuel& ovf
) {
    PathOutF r = resolve_tail_ool(t, d0, sw, n, i, res, cur, m, ns_last, flags, ovf);
    ovf = r.f;
    return r.o;
}

// Resolves segments sw[0..n) of a path written in def `d` (scope module m, crate cr); the last segment in `ns_last`.
__attribute__((noinline)) PathOutF resolve_segs_ool(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, uint d, uint m, uint cr,
    thread const uint* sw, uint n, uint ns_last, uint ed_idx, RFuel ovf
) {
    PathOut o; o.res = 0u; o.rest = 0u; o.flags = 0u;
    if (n == 0u) { o.res = res_make(RC_ERR, 0u); o.flags = PF_UNRESOLVED; return pathf(o, ovf); }
    uint3 none3 = uint3(NONE, NONE, NONE);
    uint i = 0, res = 0, cur = NONE;
    uint w = sw[0];
    if (w == SEG_SELF_TY) {
        res = self_res(d0, d, ovf);
        // `Self` as a value (`Self(..)`, `Self`): the constructor of the impl's type.
        if (n == 1u && ns_last == NS_VALUE && res_class(res) == RC_SELF_TY_ALIAS) res = res_make(RC_SELF_CTOR, res_payload(res));
        i = 1;
    } else if (w == SEG_ROOT) {
        if (n < 2u) { o.res = res_make(RC_ERR, 0u); o.flags = PF_UNRESOLVED; o.rest = n; return pathf(o, ovf); }
        uint c2;
        if (ed_idx == 0u) c2 = cr; else c2 = ext_find(t, cr, sw[1], ovf);
        if (c2 == NONE || sw[1] >= SEG_SPECIAL) {
            o.res = res_make(RC_ERR, 0u); o.flags = PF_UNRESOLVED; o.rest = n - 1u;
            return pathf(o, ovf);
        }
        if (ed_idx == 0u) {
            i = 1;
            res = res_make(RC_DEF, t.croot_def[c2]);
            cur = t.croot[c2];
        } else {
            i = 2;
            res = res_make(RC_DEF, t.croot_def[c2]);
            cur = t.croot[c2];
        }
    } else if (w == SEG_CRATE || (w & 0xFF000000u) == SEG_DOLLAR) {
        uint k = (w == SEG_CRATE) ? cr : (w & 0xFFFFFFu);
        res = res_make(RC_DEF, t.croot_def[k]);
        cur = t.croot[k];
        i = 1;
    } else if (w == SEG_SELF_MOD || w == SEG_SUPER) {
        cur = m;
        uint k = 0;
        while (k < n && (sw[k] == SEG_SELF_MOD || sw[k] == SEG_SUPER)) {
            if (sw[k] == SEG_SUPER) {
                uint p = t.cinfo[cur].y;
                if (p == NONE) {
                    o.res = res_make(RC_ERR, 0u); o.flags = PF_UNRESOLVED; o.rest = n - k;
                    return pathf(o, ovf);
                }
                cur = p;
            }
            k++;
        }
        i = k;
        res = res_make(RC_DEF, t.cinfo[cur].x);
    } else {
        if (w >= SEG_SPECIAL) {
            o.res = res_make(RC_ERR, 0u); o.flags = PF_UNRESOLVED; o.rest = n;
            return pathf(o, ovf);
        }
        uint ns0 = (n == 1u) ? ns_last : NS_TYPE;
        res = first_named(t, a, d0, n_defs, d, m, cr, w, ns0, o.flags, ovf);
        if (res == 0u) { o.res = res_make(RC_ERR, 0u); o.flags |= PF_UNRESOLVED; o.rest = n; return pathf(o, ovf); }
        i = 1;
    }
    if (res == 0u) { o.res = res_make(RC_ERR, 0u); o.flags |= PF_UNRESOLVED; o.rest = n - i; return pathf(o, ovf); }
    PathOut tl = resolve_tail(t, d0, sw, n, i, res, cur, m, ns_last, o.flags, ovf);
    // Edition 2015 `::krate::...` fallback to extern prelude when absent from the crate root.
    if (w == SEG_ROOT && ed_idx == 0u && (tl.flags & PF_UNRESOLVED) != 0u && tl.rest == n - 1u
        && (n > 2u || ns_last == NS_TYPE))
    {
        uint c2 = ext_find(t, cr, sw[1], ovf);
        if (c2 != NONE) {
            tl = resolve_tail(
                t, d0, sw, n, 2u, res_make(RC_DEF, t.croot_def[c2]), t.croot[c2], m, ns_last, o.flags, ovf
            );
        }
    }
    return pathf(tl, ovf);
}

// `resolve_segs_ool` with the thread's fuel in and out.
__attribute__((always_inline)) inline PathOut resolve_segs(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, uint d, uint m, uint cr,
    thread const uint* sw, uint n, uint ns_last, uint ed_idx, thread RFuel& ovf
) {
    PathOutF r = resolve_segs_ool(t, a, d0, n_defs, d, m, cr, sw, n, ns_last, ed_idx, ovf);
    ovf = r.f;
    return r.o;
}

// Only bare generic arguments (`Foo<N>`) fall back to the value namespace after a type miss.
inline bool may_be_const(thread const Arena& a, uint i, uint n) {
    if (n != 1u || kind_of(a.head[i]) != K_TY_PATH || a.size[i] != 2u) return false;
    uint ph = a.head[a.parent[i]];
    return (kind_of(ph) == K_GENERIC_ARGS || (kind_of(ph) == K_PATH_SEG && (flags_of(ph) & A_F_ANGLE) != 0u))
        && (flags_of(a.head[i + 1u]) & (A_F_ANGLE | A_F_PAREN_ARGS)) == 0u;
}

inline PathOut resolve_header(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, uint d, uint m, uint cr,
    thread const uint* sw, uint n, uint ed, uint node, thread RFuel& ovf
) {
    PathOut p = resolve_segs(t, a, d0, n_defs, d, m, cr, sw, n, NS_TYPE, ed, ovf);
    if ((p.flags & PF_UNRESOLVED) != 0u && may_be_const(a, node, n))
        p = resolve_segs(t, a, d0, n_defs, d, m, cr, sw, n, NS_VALUE, ed, ovf);
    return p;
}

// `<T as Trait>::Name` from the resolution `o` of its trait path (the first `nt` of `n` segments): the trait's item
// `Name` when it has one, else the trait with the rest left. Twin: `twin::paths::qself_finish`.
__attribute__((always_inline)) inline PathOut qself_finish(
    thread const Tab& t, PathOut o, thread const uint* sw, uint n, uint nt, uint ns_last, uint m, thread RFuel& ovf
) {
    o.rest += n - nt;
    if (o.rest == 1u && res_class(o.res) == RC_DEF) {
        uint tc = t.d1[res_payload(o.res)].y;
        if (tc != NONE && t.cinfo[tc].z == DK_TRAIT && nt < n && sw[nt] < SEG_SPECIAL) {
            Look r = look_in(t, tc, ns_last, sw[nt], NONE, uint3(NONE, NONE, NONE), m, ovf);
            if (r.status == LK_FOUND) { o.res = r.res; o.rest = 0u; }
        }
    }
    o.flags |= PF_QSELF;
    return o;
}

// `<T as Trait>::Name`: the trait path is the first `nt` segments; Name is looked up in the trait when it is an item of
// the trait itself (rustc then gives the assoc item), else the trait is returned with the segments left over.
__attribute__((noinline)) PathOutF resolve_qself_ool(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, uint d, uint m, uint cr,
    thread const uint* sw, uint n, uint nt, uint ns_last, uint ed_idx, RFuel ovf
) {
    PathOut o; o.res = 0u; o.rest = n; o.flags = 0u;
    if (nt != 0u && nt <= n) {
        PathOut tp = resolve_segs(t, a, d0, n_defs, d, m, cr, sw, nt, NS_TYPE, ed_idx, ovf);
        PathOut q = qself_finish(t, tp, sw, n, nt, ns_last, m, ovf);
        return pathf(q, ovf);
    }
    o.flags |= PF_QSELF;
    return pathf(o, ovf);
}

// `resolve_qself_ool` with the thread's fuel in and out.
__attribute__((always_inline)) inline PathOut resolve_qself(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, uint d, uint m, uint cr,
    thread const uint* sw, uint n, uint nt, uint ns_last, uint ed_idx, thread RFuel& ovf
) {
    PathOutF r = resolve_qself_ool(t, a, d0, n_defs, d, m, cr, sw, n, nt, ns_last, ed_idx, ovf);
    ovf = r.f;
    return r.o;
}

kernel void res_paths(
    TAB_PARAMS,
    device const uint*  head      [[buffer(17)]],
    device const uint*  parent    [[buffer(18)]],
    device const uint*  size      [[buffer(19)]],
    device const uint*  tok_lo    [[buffer(20)]],
    device const uint*  payload   [[buffer(21)]],
    device const uint*  tok_ctx   [[buffer(22)]],
    device const uint*  ctx_crate [[buffer(23)]],
    device const uint4* d0        [[buffer(24)]],
    device const uint*  pnode     [[buffer(25)]],
    device uint*        pres      [[buffer(26)]],
    device uint*        pflags    [[buffer(27)]],
    constant Params&    P         [[buffer(28)]],
    device const uint4* crates    [[buffer(29)]],
    device const uint*  cnt       [[buffer(BUF_N)]],   // cnt[0] = paths, cnt[SLOT_STRIDE] = defs (adjacent aligned slots)
    uint tid [[thread_position_in_grid]]
) {
    // Part `P.part` of the paths (dispatched over all of them: the threads past its share return).
    uint2 pr = part_range(cnt[0], P.part, P.parts);
    uint p = pr.x + tid;
    if (p >= pr.y) return;
    device atomic_uint* pool = &tstatus[P.pool];
    RFuel ovf = rfuel(pool, RCAP(P, PATHS));
    Arena a = { head, parent, size, tok_lo, payload };
    Tab t = MAKE_TAB(P);
    uint n_defs = cnt[SLOT_STRIDE];
    uint node = pnode[p];
    // The enclosing def (or FILE), and whether the path sits inside a body or in the header of an item declared inside
    // one (block-local names are in scope there: the body resolver resolves it, `res_body_paths`). CPU twin:
    // `cpu::paths::resolve`.
    uint up = parent[node];
    uint dn = NONE;
    bool in_body = false;
    for (uint f = 0u; up != NONE && !in_body; f++) {
        if (!rtake(ovf, f >= FUEL_UP)) { up = NONE; break; }
        uint k = kind_of(head[up]);
        if (k == K_FN_BODY || k == K_CONST_INIT || k == K_ARRAY_LEN || k == K_DISCR || k == K_CONST_ARG) in_body = true;
        if (dn == NONE && (k == K_FILE || is_def_kind(k))) dn = up;
        up = parent[up];
    }
    if (in_body || dn == NONE) {
        pres[p] = 0u;
        pflags[p] = in_body ? PF_IN_BODY : PF_UNRESOLVED;
        if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&t.status[ST_FUEL], 1u, memory_order_relaxed);
        return;
    }
    uint d = (kind_of(head[dn]) == K_FILE) ? NONE : def_of_node0(d0, n_defs, dn, ovf);
    uint m, cr;
    if (d != NONE) {
        m = t.d1[d].x;
        cr = t.d1[d].z;
    } else {
        pres[p] = 0u;
        pflags[p] = PF_UNRESOLVED;
        return;
    }
    if (m == NONE) m = t.d1[d].y;                    // a path in the crate root's own header
    // Segment words.
    uint sw[PATH_MAX_SEGS];
    uint ns_ = 0;
    uint end = node + size[node];
    uint fk = 0u;
    // A leading `::` (`&mut ::core::fmt::Formatter` beside a module named `core`: miniz_oxide's `inflate`): as in a
    // body (`node_words`).
    bool global = (flags_of(head[node]) & A_F_GLOBAL) != 0u;
    if (global) sw[ns_++] = SEG_ROOT;
    uint first_seg_tok = tok_lo[node];
    bool have_first = false;
    for (uint c = node + 1u; c < end; c += size[c]) {
        if (!rtake(ovf, ++fk > FUEL_KIDS)) break;
        if (kind_of(head[c]) != K_PATH_SEG) continue;
        if (ns_ >= PATH_MAX_SEGS) break;
        if (!have_first) { first_seg_tok = tok_lo[c]; have_first = true; }
        sw[ns_++] = seg_word(payload, tok_lo, wk, tok_ctx, ctx_crate, P.has_hyg, cr, c);
    }
    uint hd = head[node];
    bool qself = kind_of(hd) == K_TY_PATH && (flags_of(hd) & A_F_QSELF) != 0u;
    uint ed = crates[cr].w & 3u;
    uint nt = payload[node] + (global ? 1u : 0u);
    PathOut o;
    o.res = 0u; o.rest = 0u; o.flags = PF_UNRESOLVED;
    // Def-site hygiene of opaque `macro` (2.0) / `Span::def_site()`: resolve in the macro's defining module first
    // (so a call-site item of the same name cannot shadow a def-site import, e.g. `compile_time_machine!`'s
    // `MemoryKind`), falling back to the call-site module if unresolved.
    if (P.has_hyg != 0u && P.n_ctx != 0u) {
        uint site = ctx_crate[P.n_ctx + tok_ctx[first_seg_tok]];
        uint sd = (site == NONE) ? NONE : def_of_node0(d0, n_defs, site, ovf);
        uint sm = (sd == NONE) ? NONE : t.d1[sd].x;
        if (sm == NONE && sd != NONE) sm = t.d1[sd].y;
        if (sm != NONE && sm != m) {
            uint scr = t.d1[sd].z;
            uint sed = crates[scr].w & 3u;
            o = qself
                ? resolve_qself(t, a, d0, n_defs, d, sm, scr, sw, ns_, nt, NS_TYPE, sed, ovf)
                : resolve_header(t, a, d0, n_defs, d, sm, scr, sw, ns_, sed, node, ovf);
        }
    }
    if (o.res == 0u || res_class(o.res) == RC_ERR || (o.flags & PF_UNRESOLVED) != 0u) {
        o = qself
            ? resolve_qself(t, a, d0, n_defs, d, m, cr, sw, ns_, nt, NS_TYPE, ed, ovf)
            : resolve_header(t, a, d0, n_defs, d, m, cr, sw, ns_, ed, node, ovf);
    }
    if (o.rest > PF_REST_MASK) o.rest = PF_REST_MASK;
    pres[p] = o.res;
    pflags[p] = o.flags | o.rest;
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&t.status[ST_FUEL], 1u, memory_order_relaxed);
}

// Path queries: resolve segment words in a given scope. Serves tests, macro paths (`concorde-expand`) and the body
// resolver. qinfo = (offset into qseg, number of segments, scope module container, def whose generics are in scope
// (or NONE)); `qns` is the final segment's namespace (`NS_TYPE`, `NS_VALUE`, `NS_MACRO`) or `QUERY_GENERIC_ARG`.
kernel void res_query(
    TAB_PARAMS,
    device const uint*  head      [[buffer(17)]],
    device const uint*  parent    [[buffer(18)]],
    device const uint*  size      [[buffer(19)]],
    device const uint*  tok_lo    [[buffer(20)]],
    device const uint*  payload   [[buffer(21)]],
    device const uint4* d0        [[buffer(22)]],
    device const uint4* crates    [[buffer(23)]],
    device const uint*  qseg      [[buffer(24)]],
    device const uint4* qinfo     [[buffer(25)]],   // (offset, count, scope, def)
    device uint2*       qout      [[buffer(26)]],   // (res, flags | rest)
    constant Params&    P         [[buffer(28)]],
    constant uint&      n_defs    [[buffer(29)]],
    constant uint&      n         [[buffer(BUF_N)]],
    device const uint*  qns       [[buffer(27)]],
    uint q [[thread_position_in_grid]]
) {
    if (q >= n) return;
    device atomic_uint* pool = &tstatus[P.pool];
    RFuel ovf = rfuel(pool, RES_CAP_QUERY);
    Arena a = { head, parent, size, tok_lo, payload };
    Tab t = MAKE_TAB(P);
    uint4 qi = qinfo[q];
    uint sw[PATH_MAX_SEGS];
    uint cnt = min(qi.y, PATH_MAX_SEGS);
    for (uint i = 0; i < cnt; i++) sw[i] = qseg[qi.x + i];
    uint m = qi.z;
    uint cr = t.cinfo[m].w;
    uint ed = crates[cr].w & 3u;
    bool arg = qns[q] == QUERY_GENERIC_ARG;
    PathOut o = resolve_segs(t, a, d0, n_defs, qi.w, m, cr, sw, cnt, arg ? NS_TYPE : qns[q], ed, ovf);
    if (arg && (o.flags & PF_UNRESOLVED) != 0u)
        o = resolve_segs(t, a, d0, n_defs, qi.w, m, cr, sw, cnt, NS_VALUE, ed, ovf);
    if (o.rest > PF_REST_MASK) o.rest = PF_REST_MASK;
    qout[q] = uint2(o.res, o.flags | o.rest);
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&t.status[ST_FUEL], 1u, memory_order_relaxed);
}
