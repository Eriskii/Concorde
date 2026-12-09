// Stage 9 (on demand): paths inside bodies. One thread per body walks the nodes of the body in order and keeps
//  - the locals in scope: `(name, binding node, visible from node, scope end node)` in a per-body scratch slice;
//    a local is visible at node `i` if `vis_from <= i < scope_end`, so nothing has to be popped;
//  - the enclosing blocks that declare items or `use`s (block scopes).
// Lookup order of a first segment: locals (value namespace), block items and block `use`s (innermost first), the
// generic parameters and module scope of the owner item (as for headers). Later segments continue as in headers.
//
// Visibility of bindings: a `let` binds after the whole statement, a match arm from its pattern on (guard and body),
// closure parameters in the closure, a `for` pattern in the loop body, `if let` / `while let` bindings after the
// `let` expression until the end of the then block; fn parameters in the whole body.
// Not handled: macro paths, hygiene of locals (all tokens count as one context), glob imports in blocks.

#define BODY_BLOCKS 16u

struct BodyPath { uint node; uint res; uint flags; };

inline bool body_path_kind(uint k) {
    return k == K_E_PATH || k == K_TY_PATH || k == K_TRAIT_BOUND || k == K_PAT_PATH || k == K_PAT_IDENT
        || k == K_E_FIELD_INIT || k == K_PAT_FIELD;
}

// Number of nodes of the body that get a result (shorthand field patterns / initialisers count once).
kernel void res_body_count(
    device const uint*  head   [[buffer(0)]],
    device const uint*  size   [[buffer(1)]],
    device const uint*  bodies [[buffer(2)]],   // body leaf nodes
    device uint*        bcount [[buffer(3)]],
    constant uint&      n      [[buffer(BUF_N)]],
    uint t [[thread_position_in_grid]]
) {
    if (t >= n) return;
    uint b = bodies[t];
    uint cnt = 0;
    for (uint i = b + 1u; i < b + size[b]; i++) {
        uint h = head[i];
        uint k = kind_of(h);
        if (k == K_FN_BODY || k == K_CONST_INIT) { i += size[i] - 1u; continue; }   // a nested item's body: its own
        if (!body_path_kind(k)) continue;
        uint fl = flags_of(h);
        if (k == K_E_FIELD_INIT && (fl & A_F_FI_SHORTHAND) == 0u) continue;
        if (k == K_PAT_FIELD && (fl & A_F_SHORTHAND) == 0u) continue;
        cnt++;
    }
    bcount[t] = cnt;
}

inline bool is_type_item(uint k) {
    return k == K_STRUCT || k == K_UNION || k == K_ENUM || k == K_TRAIT || k == K_TYPE_ALIAS || k == K_MOD;
}

// Items declared directly in block `blk` named `name`, in namespace `ns`.
inline uint block_item(
    thread const Arena& a, device const uint4* d0, uint n_defs, uint blk, uint name, uint ns
) {
    uint end = blk + a.size[blk];
    for (uint c = blk + 1u; c < end; c += a.size[c]) {
        uint k = kind_of(a.head[c]);
        if (a.payload[c] != name) continue;
        bool ok = false;
        if (ns == NS_TYPE) ok = is_type_item(k);
        else if (ns == NS_VALUE) ok = (k == K_FN || k == K_CONST || k == K_STATIC)
            || ((k == K_STRUCT) && (flags_of(a.head[c]) & A_F_NAMED) == 0u);
        if (ok) {
            uint d = def_of_node0(d0, n_defs, c);
            if (d != NONE) return res_make(RC_DEF, d);
        }
    }
    return 0u;
}

inline bool block_has_scope_items(thread const Arena& a, uint blk) {
    uint end = blk + a.size[blk];
    uint seen = 0;
    for (uint c = blk + 1u; c < end; c += a.size[c]) {
        uint k = kind_of(a.head[c]);
        if (is_def_kind(k) && k != K_EXTERN_BLOCK && k != K_MACRO_RULES && k != K_IMPL) return true;
        if (k == K_USE) return true;
        if (++seen > 64u) break;       // long blocks: only the leading statements are checked for scope items
    }
    return false;
}

// `use` items of block `blk`: the leaf that binds `name`, resolved as a path in the owner's scope. 0 if none.
__attribute__((noinline)) uint block_use(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, uint blk, uint name, uint ns,
    uint d, uint m, uint cr, uint ed, device const uint* wk, thread uint& ovf
) {
    uint end = blk + a.size[blk];
    for (uint c = blk + 1u; c < end; c += a.size[c]) {
        if (kind_of(a.head[c]) != K_USE) continue;
        uint uend = c + a.size[c];
        for (uint lf = c + 1u; lf < uend; lf++) {
            if (kind_of(a.head[lf]) != K_USE_TREE || (flags_of(a.head[lf]) & (A_F_GROUP | A_F_GLOB)) != 0u) continue;
            uint chain[CHAIN_MAX];
            uint use_node;
            uint depth = tree_chain(a, lf, chain, use_node);
            uint sw[16];
            uint cnt = 0;
            if ((flags_of(a.head[chain[depth - 1u]]) & A_F_GLOBAL) != 0u) sw[cnt++] = SEG_ROOT;
            for (uint ci = depth; ci > 0u; ci--) {
                uint tn = chain[ci - 1u];
                uint nsg = tree_segs(a, tn);
                uint s = tn + 1u;
                for (uint q = 0; q < nsg && cnt < 16u; q++, s += a.size[s]) sw[cnt++] = seg_word(a.payload, a.tok_lo, wk, a.payload, a.payload, 0u, cr, s);
            }
            if (cnt >= 2u && sw[cnt - 1u] == SEG_SELF_MOD && (flags_of(a.head[lf]) & A_F_GLOB) == 0u) cnt--;
            if (cnt == 0u) continue;
            uint alias = a.payload[lf];
            uint bound = (alias != NONE) ? alias : sw[cnt - 1u];
            if (bound != name || alias == SYM_UNDERSCORE) continue;
            PathOut o = resolve_segs(t, a, d0, n_defs, d, m, cr, sw, cnt, ns, ed, ovf);
            if (o.res != 0u && res_class(o.res) != RC_ERR) return o.res;
        }
    }
    return 0u;
}

struct Scope {
    uint blocks[BODY_BLOCKS];
    uint nb;
    uint nl;
};

// Adds a local (compacting expired ones first when the slice is full). Returns false on overflow.
inline bool add_local(device uint4* locals, uint cap, thread Scope& sc, uint name, uint node, uint vis_from, uint scope_end, uint now) {
    if (sc.nl >= cap) {
        uint w = 0;
        for (uint r = 0; r < sc.nl; r++) {
            uint4 l = locals[r];
            if (l.w > now) locals[w++] = l;
        }
        sc.nl = w;
        if (sc.nl >= cap) return false;
    }
    locals[sc.nl++] = uint4(name, node, vis_from, scope_end);
    return true;
}

kernel void res_body_paths(
    TAB_PARAMS,
    device const uint*  head    [[buffer(17)]],
    device const uint*  parent  [[buffer(18)]],
    device const uint*  size    [[buffer(19)]],
    device const uint*  tok_lo  [[buffer(20)]],
    device const uint*  payload [[buffer(21)]],
    device const uint4* d0      [[buffer(22)]],
    device const uint4* crates  [[buffer(23)]],
    device const uint*  bodies  [[buffer(24)]],   // body leaf nodes
    device const uint*  boff    [[buffer(25)]],   // exclusive scan of the counts: first output record of each body
    device uint4*       bout    [[buffer(26)]],   // (node, res, flags, 0)
    constant Params&    P       [[buffer(28)]],
    device uint4*       locals  [[buffer(29)]],
    constant uint&      n       [[buffer(BUF_N)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= n) return;
    Arena a = { head, parent, size, tok_lo, payload };
    Tab t = MAKE_TAB(P);
    uint b = bodies[tid];
    uint out = boff[tid];
    uint first_out = out;
    uint n_defs = P.n_defs;
    uint ovf = 0;
    // Owner: the nearest def above the body leaf.
    uint up = parent[b];
    while (up != NONE && !is_def_kind(kind_of(head[up]))) up = parent[up];
    uint d = (up == NONE) ? NONE : def_of_node0(d0, n_defs, up);
    uint end = b + size[b];
    if (d == NONE) { return; }
    uint m = t.d1[d].x;
    uint cr = t.d1[d].z;
    if (m == NONE) m = t.d1[d].y;
    uint ed = crates[cr].w & 3u;
    device uint4* lcl = locals + tid * P.locals_cap;
    Scope sc; sc.nb = 0; sc.nl = 0;
    uint nested_until = 0u;   // inside a nested item (its header): no locals of this body, no new bindings
    uint nested_def = NONE;   // ... and that item's generics are the ones in scope there
    bool nested_binds = true; // the nested item's parameters are bindings (a fn with a body)
    uint self_node = NONE;    // the `self` parameter of the owner fn

    // Items and `use`s of the blocks around the owner (a nested fn sees them, not the locals).
    {
        uint anc[BODY_BLOCKS];
        uint na = 0;
        for (uint q = parent[up]; q != NONE && na < BODY_BLOCKS; q = parent[q])
            if (kind_of(head[q]) == K_E_BLOCK && block_has_scope_items(a, q)) anc[na++] = q;
        for (uint r = na; r > 0u; r--) sc.blocks[sc.nb++] = anc[r - 1u];
    }

    // Parameters of the owner fn: visible in the whole body.
    if (kind_of(head[up]) == K_FN) {
        uint params = find_child(a, up, K_PARAMS);
        if (params != NONE) {
            uint sp0 = params + 1u;
            if (sp0 < params + size[params] && kind_of(head[sp0]) == K_SELF_PARAM) self_node = sp0;
            for (uint i = params + 1u; i < params + size[params]; i++) {
                uint k = kind_of(head[i]);
                uint fl = flags_of(head[i]);
                bool bind = k == K_PAT_IDENT || (k == K_PAT_FIELD && (fl & A_F_SHORTHAND) != 0u);
                if (bind && payload[i] != NONE && payload[i] != SYM_UNDERSCORE)
                    if (!add_local(lcl, P.locals_cap, sc, payload[i], i, 0u, end, 0u)) ovf = 1;
            }
        }
    }

    for (uint i = b + 1u; i < end; i++) {
        uint h = head[i];
        uint k = kind_of(h);
        uint fl = flags_of(h);
        if (k == K_FN_BODY || k == K_CONST_INIT) { i += size[i] - 1u; continue; }
        while (sc.nb > 0u && i >= sc.blocks[sc.nb - 1u] + size[sc.blocks[sc.nb - 1u]]) sc.nb--;
        if (is_def_kind(k) && k != K_TYPE_PARAM && k != K_CONST_PARAM && k != K_FIELD && k != K_VARIANT && k != K_MACRO_RULES) {
            nested_until = max(nested_until, i + size[i]);
            nested_def = def_of_node0(d0, n_defs, i);
            nested_binds = (k == K_FN) ? ((fl & A_F_HAS_BODY) != 0u) : false;
        }
        bool nested = i < nested_until;
        uint dd = (nested && nested_def != NONE) ? nested_def : d;   // the def whose generics are in scope
        if (k == K_E_BLOCK) {
            if (block_has_scope_items(a, i)) {
                if (sc.nb < BODY_BLOCKS) sc.blocks[sc.nb++] = i; else ovf = 1;
            }
            continue;
        }
        if (!body_path_kind(k)) continue;
        if (k == K_E_FIELD_INIT && (fl & A_F_FI_SHORTHAND) == 0u) continue;
        if (k == K_PAT_FIELD && (fl & A_F_SHORTHAND) == 0u) continue;

        // Segment words and namespace of this path node.
        uint sw[PATH_MAX_SEGS];
        uint cnt = 0;
        uint ns_last = NS_VALUE;
        bool qself = false;
        uint nt = 0;
        bool pat_binding_candidate = false;
        if (k == K_PAT_IDENT || k == K_PAT_FIELD || k == K_E_FIELD_INIT) {
            sw[cnt++] = payload[i];
            pat_binding_candidate = (k == K_PAT_IDENT) && (fl & (A_F_PAT_REF | A_F_PAT_MUT | A_F_HAS_SUB)) == 0u;
        } else {
            uint e2 = i + size[i];
            for (uint c = i + 1u; c < e2; c += size[c]) {
                if (kind_of(head[c]) == K_PATH_SEG && cnt < PATH_MAX_SEGS)
                    sw[cnt++] = seg_word(payload, tok_lo, wk, payload, payload, 0u, cr, c);
            }
            qself = (k == K_TY_PATH || k == K_E_PATH || k == K_PAT_PATH) && (fl & A_F_QSELF) != 0u;
            nt = payload[i];
            if (k == K_TY_PATH || k == K_TRAIT_BOUND) ns_last = NS_TYPE;
            uint par = parent[i];
            uint pk = kind_of(head[par]);
            if (k == K_E_PATH && pk == K_E_STRUCT) ns_last = NS_TYPE;
            if (k == K_PAT_PATH && pk == K_PAT_STRUCT) ns_last = NS_TYPE;
        }
        PathOut o; o.res = 0u; o.rest = 0u; o.flags = 0u;
        bool done = false;
        // 1. Locals, block items and block uses for the first segment.
        uint w0 = (cnt > 0u) ? sw[0] : NONE;
        if (k == K_E_PATH && cnt == 1u && w0 == SEG_SELF_MOD && self_node != NONE && !nested) {
            o.res = res_make(RC_LOCAL, self_node);
            done = true;
        }
        if (!done && !qself && cnt > 0u && w0 < SEG_SPECIAL) {
            uint ns0 = (cnt == 1u) ? ns_last : NS_TYPE;
            uint first = 0u;
            if (ns0 == NS_VALUE && !nested && !(k == K_PAT_IDENT && !pat_binding_candidate)) {
                for (uint r = sc.nl; r > 0u && first == 0u; r--) {
                    uint4 l = lcl[r - 1u];
                    if (l.x == w0 && l.z <= i && i < l.w) first = res_make(RC_LOCAL, l.y);
                }
            }
            for (uint r = sc.nb; r > 0u && first == 0u; r--) {
                first = block_item(a, d0, n_defs, sc.blocks[r - 1u], w0, ns0);
                if (first == 0u) first = block_use(t, a, d0, n_defs, sc.blocks[r - 1u], w0, ns0, d, m, cr, ed, wk, ovf);
            }
            if (first == 0u && cnt == 1u && ns_last == NS_TYPE) {
                // A const item or const parameter used as a generic argument.
                for (uint r = sc.nb; r > 0u && first == 0u; r--) first = block_item(a, d0, n_defs, sc.blocks[r - 1u], w0, NS_VALUE);
            }
            if (first == 0u) first = first_named(t, a, d0, n_defs, dd, m, cr, w0, ns0, ns_last, cnt, o.flags, ovf);
            if (first != 0u) {
                o = resolve_tail(t, d0, sw, cnt, 1u, first, NONE, m, ns_last, o.flags, ovf);
                done = true;
            }
        }
        if (!done) {
            if (qself) {
                o = resolve_qself(t, a, d0, n_defs, dd, m, cr, sw, cnt, nt, ns_last, ed, ovf);
            } else if (cnt > 0u) {
                o = resolve_segs(t, a, d0, n_defs, dd, m, cr, sw, cnt, ns_last, ed, ovf);
            } else {
                o.res = res_make(RC_ERR, 0u); o.flags = PF_UNRESOLVED;
            }
        }
        // 2. Bindings: an identifier pattern is a fresh binding unless it names a constant or a unit constructor.
        bool binding = false;
        if (k == K_PAT_IDENT || k == K_PAT_FIELD) {
            bool is_const = false;
            if (res_class(o.res) == RC_DEF && o.rest == 0u && k == K_PAT_IDENT && pat_binding_candidate) {
                uint dk_ = def_kind_of(d0[res_payload(o.res)]);
                is_const = (dk_ == DK_CONST || dk_ == DK_CONST_PARAM || dk_ == DK_VARIANT || dk_ == DK_STRUCT)
                    && (dk_ == DK_CONST || dk_ == DK_CONST_PARAM || (def_attrs_of(d0[res_payload(o.res)]) & DA_HAS_CTOR) != 0u);
            }
            if (!is_const && payload[i] != SYM_UNDERSCORE && nested && nested_binds) {
                // A parameter of a nested fn: a binding of that item (its own body thread sees it as a local).
                o.res = res_make(RC_LOCAL, i);
                o.rest = 0u;
                o.flags = 0u;
            }
            if (!is_const && payload[i] != SYM_UNDERSCORE && !nested) {
                binding = true;
                o.res = res_make(RC_LOCAL, i);
                o.rest = 0u;
                o.flags = 0u;
                // Where does it become visible, and until when?
                uint owner = parent[i];
                while (owner != NONE && owner > b) {
                    uint ok = kind_of(head[owner]);
                    if (ok == K_STMT_LET || ok == K_ARM || ok == K_E_CLOSURE || ok == K_E_FOR || ok == K_E_LET) break;
                    owner = parent[owner];
                }
                uint vf = i + 1u, se = end;
                uint ok = (owner != NONE && owner > b) ? kind_of(head[owner]) : 0u;
                if (ok == K_STMT_LET) {
                    vf = owner + size[owner];
                    uint blk = parent[owner];
                    se = blk + size[blk];
                } else if (ok == K_ARM || ok == K_E_CLOSURE) {
                    se = owner + size[owner];
                } else if (ok == K_E_FOR) {
                    uint last = owner + 1u, c = owner + 1u;
                    for (; c < owner + size[owner]; c += size[c]) last = c;
                    vf = last;
                    se = owner + size[owner];
                } else if (ok == K_E_LET) {
                    // After the `let` expression, until the end of the then block (while: the loop block).
                    vf = owner + size[owner];
                    uint q = parent[owner];
                    while (q != NONE && q > b && kind_of(head[q]) != K_E_IF && kind_of(head[q]) != K_E_WHILE) q = parent[q];
                    se = vf;
                    if (q != NONE && q > b) {
                        uint qend = q + size[q];
                        if (kind_of(head[q]) == K_E_WHILE) {
                            uint lc = q + 1u;
                            for (uint c = q + 1u; c < qend; c += size[c]) lc = c;
                            se = lc + size[lc];
                        } else {
                            se = qend;
                            bool in_cond = false;
                            for (uint c = q + 1u; c < qend; c += size[c]) {
                                if (c <= owner && owner < c + size[c]) { in_cond = true; continue; }
                                if (in_cond && kind_of(head[c]) == K_E_BLOCK) { se = c + size[c]; break; }
                            }
                        }
                    }
                }
                // Alternatives of an or-pattern bind the same name once.
                bool dup = false;
                for (uint r = sc.nl; r > 0u; r--) {
                    uint4 l = lcl[r - 1u];
                    if (l.x == payload[i] && l.z == vf && l.w == se) { dup = true; o.res = res_make(RC_LOCAL, l.y); break; }
                }
                if (!dup && !add_local(lcl, P.locals_cap, sc, payload[i], i, vf, se, i)) ovf = 1;
            }
        }
        (void)binding;
        if (o.rest > PF_REST_MASK) o.rest = PF_REST_MASK;
        bout[out++] = uint4(i, o.res, o.flags | o.rest, 0u);
    }
    // A local-stack or block-stack overflow is flagged in the first record of the body (bit 31 of the flags).
    if (ovf != 0u && out > first_out) bout[first_out].z |= 0x80000000u;
}
