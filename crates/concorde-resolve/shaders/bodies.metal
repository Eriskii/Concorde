// Stage 9: paths inside bodies. One thread per body walks the nodes of the body in order and keeps
//  - the locals in scope: `(name, binding node, visible from node, scope end node)` in a per-body scratch slice;
//    a local is visible at node `i` if `vis_from <= i < scope_end`, so nothing has to be popped;
//  - the enclosing blocks that declare items or `use`s (block scopes).
// Lookup order of a first segment: locals (value namespace), block items and block `use`s (innermost first), the
// generic parameters and module scope of the owner item (as for headers). Later segments continue as in headers.
//
// Visibility of bindings: a `let` binds after the whole statement, a match arm from its pattern on (guard and body),
// closure parameters in the closure, a `for` pattern in the loop body, `if let` / `while let` bindings after the
// `let` expression until the end of the then block (of the arm for an `if let` guard); the patterns of the fn's
// parameters in the whole body.
// Not handled: macro paths, hygiene of locals (all tokens count as one context), glob imports in blocks.
// The scope lookups (block items and `use`s, segment words, the lookup cache) are in `scope.metal`.
//
// The CPU twin (`src/twin/bodies.rs`, `src/twin/scope.rs`) follows these files statement for statement; every loop
// has fuel (`FUEL_*`, and the thread's fuel in time, `rtake`), and each body's status word (`BST_*`) follows the path
// records: `bout[out_cap + t].x`. Thread
// `tid` takes body `bodies[n + tid]` (the dispatch order), and its records and status go where that body's place in
// the list says.

#define BODY_BLOCKS 16u
// Marks of body-local `macro_rules!` a use's context may lose to see a local (twin: `twin::bodies::LOCAL_MARKS`).
#define LOCAL_MARKS 8u

// Hygiene of locals: a use (node `u`) sees the binding at node `bind` (visible from node `vis`) only if their names
// carry the same syntax context, after the marks of `macro_rules!` declared inside a body come off the use's
// (`ctx_crate[2 n_ctx + c]`, the parent context, or NONE), each only for a binding visible where its macro is declared
// (`ctx_crate[3 n_ctx + c]`, that node, or NONE). The binding's name token follows `ref` and `mut`. Twin:
// `twin::locals::same_local_ctx`.
// The syntax context of binding `bind`'s name (its token follows `ref` and `mut`); 0 without hygiene. Twin:
// `twin::locals::name_ctx`.
inline uint name_ctx(thread const Arena& a, uint bind, device const uint* tok_ctx, uint hy) {
    if (hy == 0u) return 0u;
    uint fl = flags_of(a.head[bind]);
    uint nt = a.tok_lo[bind] + ((fl & A_F_PAT_REF) != 0u ? 1u : 0u) + ((fl & A_F_PAT_MUT) != 0u ? 1u : 0u);
    return tok_ctx[nt];
}

inline bool same_local_ctx(
    thread const Arena& a, uint bind, uint vis, uint u, device const uint* tok_ctx, device const uint* ctx_crate,
    uint hy, uint n_ctx
) {
    if (hy == 0u) return true;
    uint b = name_ctx(a, bind, tok_ctx, hy);
    uint c = tok_ctx[a.tok_lo[u]];
    for (uint s = 0u; s < LOCAL_MARKS; s++) {  // fuel: bounded
        if (c == b) return true;
        uint p = (n_ctx != 0u) ? ctx_crate[2u * n_ctx + c] : NONE;
        if (p == NONE) return false;
        uint def = ctx_crate[3u * n_ctx + c];
        if (def != NONE && vis > def) return false;
        c = p;
    }
    return c == b;
}

inline bool body_path_kind(uint k) {
    return k == K_E_PATH || k == K_TY_PATH || k == K_TRAIT_BOUND || k == K_PAT_PATH || k == K_PAT_IDENT
        || k == K_E_FIELD_INIT || k == K_PAT_FIELD;
}

// Whether node `i` of kind `k` gets a record (shorthand field patterns and initialisers only; the leaves of `use`
// trees, not their groups).
inline bool gets_record(device const uint* head, uint i, uint k) {
    uint fl = flags_of(head[i]);
    if (k == K_USE_TREE) return (fl & A_F_GROUP) == 0u;
    if (!body_path_kind(k)) return false;
    if (k == K_E_FIELD_INIT && (fl & A_F_FI_SHORTHAND) == 0u) return false;
    if (k == K_PAT_FIELD && (fl & A_F_SHORTHAND) == 0u) return false;
    return true;
}

// The pattern of parameter `pr` (its first child of a pattern kind), or NONE.
__attribute__((always_inline)) inline uint param_pattern(thread const Arena& a, uint pr, thread RFuel& ovf) {
    uint end = pr + a.size[pr];
    uint f = 0u;
    for (uint c = pr + 1u; c < end; c += a.size[c]) {
        if (!rtake(ovf, ++f > FUEL_KIDS)) break;
        uint k = kind_of(a.head[c]);
        if (k >= K_PAT_WILD && k <= K_PAT_CONST) return c;
    }
    return NONE;
}

// Per body: its number of records (nested items' bodies are their own), at `counts[t]`, and a bound on its locals
// (the identifier and shorthand field patterns of the body and of the owner fn's parameters), at `counts[n + 1 + t]`.
// One exclusive scan over the `2n + 2` words gives the record offsets and, less `counts[n + 1]`, the locals offsets.
kernel void res_body_count(
    device const uint*  head   [[buffer(0)]],
    device const uint*  parent [[buffer(1)]],
    device const uint*  size   [[buffer(2)]],
    device const uint*  bodies [[buffer(3)]],   // body leaf nodes, then the body each thread takes (2n words)
    device uint*        counts [[buffer(4)]],
    device atomic_uint* cstat  [[buffer(5)]],   // BST_FUEL if a walk ran out of fuel, then the command buffer's pool
    constant uint4&     np     [[buffer(BUF_N)]],   // the bodies, and the part (`part_range`) this dispatch takes
    uint tid0 [[thread_position_in_grid]]
) {
    uint n = np.x;
    uint2 pr = part_range(n, np.y, np.z);
    uint tid = pr.x + tid0;
    if (tid >= pr.y) return;
    RFuel ovf = rfuel(&cstat[1], RES_CAP_BODY_COUNT);
    uint t = bodies[n + tid];
    uint b = bodies[t];
    uint end = b + size[b];
    uint cnt = 0, nloc = 0, f = 0;
    for (uint i = b + 1u; i < end; i++) {
        if (!rtake(ovf, ++f > FUEL_WALK)) break;
        uint k = kind_of(head[i]);
        if (k == K_FN_BODY || k == K_CONST_INIT) { i += size[i] - 1u; continue; }
        if (gets_record(head, i, k)) {
            cnt++;
            if (k == K_PAT_IDENT || k == K_PAT_FIELD) nloc++;
        }
    }
    uint up = parent[b];
    uint fu = 0u;
    while (up != NONE && !is_def_kind(kind_of(head[up]))) {
        if (!rtake(ovf, ++fu > FUEL_UP)) { up = NONE; break; }
        up = parent[up];
    }
    if (up != NONE && kind_of(head[up]) == K_FN) {
        Arena a = { head, parent, size, head, head };
        uint params = find_child(a, up, K_PARAMS, ovf);
        if (params != NONE) {
            uint pend = params + size[params];
            uint fp = 0u;
            for (uint pr = params + 1u; pr < pend; pr += size[pr]) {
                if (!rtake(ovf, ++fp > FUEL_KIDS)) break;
                if (kind_of(head[pr]) != K_PARAM) continue;
                uint pat = param_pattern(a, pr, ovf);
                if (pat == NONE) continue;
                uint pe = pat + size[pat];
                uint fq = 0u;
                for (uint i = pat; i < pe; i++) {
                    if (!rtake(ovf, ++fq > FUEL_KIDS)) break;
                    uint k = kind_of(head[i]);
                    if (gets_record(head, i, k)) {
                        cnt++;
                        if (k == K_PAT_IDENT || k == K_PAT_FIELD) nloc++;
                    }
                }
            }
        }
    }
    counts[t] = cnt;
    counts[n + 1u + t] = nloc;
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_or_explicit(cstat, BST_FUEL, memory_order_relaxed);
}

struct Scope {
    uint2 blocks[BODY_BLOCKS];
    uint nb;
    uint nl;
};

// Adds a local (compacting expired ones first when the slice is full). Returns false on overflow (or out of fuel).
__attribute__((always_inline)) inline bool add_local(
    device uint4* locals, uint cap, thread Scope& sc, uint name, uint node, uint vis_from, uint scope_end, uint now,
    thread RFuel& ovf
) {
    if (sc.nl >= cap) {
        uint w = 0;
        for (uint r = 0; r < sc.nl; r++) {
            if (!rtake(ovf, r >= FUEL_LOCALS)) return false;
            uint4 l = locals[r];
            if (l.w > now) locals[w++] = l;
        }
        sc.nl = w;
        if (sc.nl >= cap) return false;
    }
    locals[sc.nl++] = uint4(name, node, vis_from, scope_end);
    return true;
}

// Where binding node `i` (inside body `b`, which ends at `end`) becomes visible (`vf`) and where its scope ends (`se`):
// a `let` binds after the statement until the end of its block, a match arm from its pattern on, closure parameters in
// the closure, a `for` pattern in the loop body, `if let` / `while let` bindings after the `let` until the end of the
// then block (the loop block), or until the end of the arm for an `if let` guard. Out of line: `vf` and `se`, and the
// thread's fuel after it, come back in the value it returns (`common.metal`).
struct ScopeF { uint vf; uint se; RFuel f; };

__attribute__((noinline)) ScopeF binding_scope_ool(thread const Arena& a, uint b, uint i, uint end, RFuel ovf) {
    uint vf, se;
    uint owner = a.parent[i];
    uint f = 0u;
    while (owner != NONE && owner > b) {
        if (!rtake(ovf, ++f > FUEL_UP)) { owner = NONE; break; }
        uint ok = kind_of(a.head[owner]);
        if (ok == K_STMT_LET || ok == K_ARM || ok == K_E_CLOSURE || ok == K_E_FOR || ok == K_E_LET) break;
        owner = a.parent[owner];
    }
    vf = i + 1u;
    se = end;
    uint ok = (owner != NONE && owner > b) ? kind_of(a.head[owner]) : 0u;
    uint oend = (owner != NONE) ? owner + a.size[owner] : 0u;
    if (ok == K_STMT_LET) {
        vf = oend;
        uint blk = a.parent[owner];
        se = blk + a.size[blk];
    } else if (ok == K_ARM || ok == K_E_CLOSURE) {
        // From the pattern on: the same start for every alternative of an or-pattern, so they bind the name once.
        vf = owner + 1u;
        se = oend;
    } else if (ok == K_E_FOR) {
        uint last = owner + 1u, c = owner + 1u;
        uint fk = 0u;
        for (; c < oend; c += a.size[c]) {
            if (!rtake(ovf, ++fk > FUEL_KIDS)) break;
            last = c;
        }
        vf = last;
        se = oend;
    } else if (ok == K_E_LET) {
        // After the `let` expression, until the end of the then block (while: the loop block).
        vf = oend;
        uint q = a.parent[owner];
        uint fu = 0u;
        while (q != NONE && q > b && kind_of(a.head[q]) != K_E_IF && kind_of(a.head[q]) != K_E_WHILE
               && kind_of(a.head[q]) != K_ARM) {
            if (!rtake(ovf, ++fu > FUEL_UP)) { q = NONE; break; }
            q = a.parent[q];
        }
        se = vf;
        if (q != NONE && q > b) {
            uint qend = q + a.size[q];
            uint fk = 0u;
            if (kind_of(a.head[q]) == K_ARM) {
                se = qend;   // an `if let` guard: its bindings are visible in the arm's body
            } else if (kind_of(a.head[q]) == K_E_WHILE) {
                uint lc = q + 1u;
                for (uint c = q + 1u; c < qend; c += a.size[c]) {
                    if (!rtake(ovf, ++fk > FUEL_KIDS)) break;
                    lc = c;
                }
                se = lc + a.size[lc];
            } else {
                se = qend;
                bool in_cond = false;
                for (uint c = q + 1u; c < qend; c += a.size[c]) {
                    if (!rtake(ovf, ++fk > FUEL_KIDS)) break;
                    if (c <= owner && owner < c + a.size[c]) { in_cond = true; continue; }
                    if (in_cond && kind_of(a.head[c]) == K_E_BLOCK) { se = c + a.size[c]; break; }
                }
            }
        }
    }
    ScopeF r; r.vf = vf; r.se = se; r.f = ovf;
    return r;
}

// `binding_scope_ool` with the thread's fuel in and out.
__attribute__((always_inline)) inline void binding_scope(
    thread const Arena& a, uint b, uint i, uint end, thread uint& vf, thread uint& se, thread RFuel& ovf
) {
    ScopeF r = binding_scope_ool(a, b, i, end, ovf);
    vf = r.vf;
    se = r.se;
    ovf = r.f;
}

// Def-site hygiene of `macro` (2.0): a path such a macro wrote that the call site left unresolved resolves in the
// module of the macro's definition, if that is another module (`const_eval_select(..)` of `const_eval_select!` in a
// `const_panic!`). Twin: `twin::scope::def_site_retry`.
__attribute__((always_inline)) inline PathOut def_site(
    thread const Tab& t, thread const Arena& a, device const uint4* d0, uint n_defs, device const uint4* crates,
    thread const Words& wd, uint i, uint k, uint dd, uint m, device const uint* tok_ctx, device const uint* ctx_crate,
    uint hy, uint n_ctx, PathOut o, thread RFuel& ovf
) {
    bool unres = o.res == 0u || res_class(o.res) == RC_ERR || (o.flags & PF_UNRESOLVED) != 0u;
    if (unres && hy != 0u && n_ctx != 0u && (k == K_E_PATH || k == K_TY_PATH || k == K_TRAIT_BOUND || k == K_PAT_PATH)) {
        uint site = ctx_crate[n_ctx + tok_ctx[a.tok_lo[i]]];
        uint sd = (site == NONE) ? NONE : def_of_node0(d0, n_defs, site, ovf);
        uint sm = (sd == NONE) ? NONE : t.d1[sd].x;
        if (sm != NONE && sm != m) {
            uint scr = t.d1[sd].z;
            uint sed = crates[scr].w & 3u;
            PathOut q = wd.qself
                ? resolve_qself(t, a, d0, n_defs, dd, sm, scr, wd.sw, wd.cnt, wd.nt, wd.ns_last, sed, ovf)
                : resolve_segs(t, a, d0, n_defs, dd, sm, scr, wd.sw, wd.cnt, wd.ns_last, sed, ovf);
            if (wd.may_be_const && (q.flags & PF_UNRESOLVED) != 0u)
                q = resolve_segs(t, a, d0, n_defs, dd, sm, scr, wd.sw, wd.cnt, NS_VALUE, sed, ovf);
            if (!(q.res == 0u || res_class(q.res) == RC_ERR || (q.flags & PF_UNRESOLVED) != 0u)) o = q;
        }
    }
    return o;
}

inline uint status_of(thread const RFuel& ovf) {
    return (((ovf.bits & OVF_DEPTH) != 0u) ? BST_DEPTH : 0u) | (((ovf.bits & OVF_FUEL) != 0u) ? BST_FUEL : 0u);
}

kernel void res_body_paths(
    TAB_PARAMS,
    device const uint*  head      [[buffer(17)]],
    device const uint*  parent    [[buffer(18)]],
    device const uint*  size      [[buffer(19)]],
    device const uint*  tok_lo    [[buffer(20)]],
    device const uint*  payload   [[buffer(21)]],
    device const uint4* d0        [[buffer(22)]],
    device const uint4* crates    [[buffer(23)]],
    device const uint*  bodies    [[buffer(24)]],   // body leaf nodes, then the body each thread takes (2n words)
    device const uint*  boff      [[buffer(25)]],   // the scanned counts of `res_body_count` (2n + 2 words)
    device uint4*       bout      [[buffer(26)]],   // (node, res, flags, 0) records, then a status record per body
    device const uint*  tok_ctx   [[buffer(27)]],
    constant Params&    P         [[buffer(28)]],
    device uint4*       locals    [[buffer(29)]],
    device const uint*  ctx_crate [[buffer(30)]],
    uint tid0 [[thread_position_in_grid]]
) {
    uint2 pr = part_range(P.n_bodies, P.part, P.parts);
    uint tid = pr.x + tid0;
    if (tid >= pr.y) return;
    device atomic_uint* pool = &tstatus[P.pool];
    RFuel ovf = rfuel(pool, RES_CAP_BODY_PATHS);
    uint out_cap = P.out_cap;
    Arena a = { head, parent, size, tok_lo, payload };
    Tab t = MAKE_TAB(P);
    uint bi = bodies[P.n_bodies + tid];                 // the body, by its place in the list
    uint b = bodies[bi];
    uint out = boff[bi];
    uint out_end = boff[bi + 1u];
    uint nb1 = P.n_bodies + 1u;
    uint loc0 = boff[nb1 + bi] - boff[nb1];             // this body's locals slice
    uint lcap = boff[nb1 + bi + 1u] - boff[nb1 + bi];
    uint n_defs = P.n_defs;
    uint hy = P.has_hyg;
    uint st = 0;
    // Owner: the nearest def above the body leaf.
    uint up = parent[b];
    uint fu = 0u;
    while (up != NONE && !is_def_kind(kind_of(head[up]))) {
        if (!rtake(ovf, ++fu > FUEL_UP)) { up = NONE; break; }
        up = parent[up];
    }
    uint d = (up == NONE) ? NONE : def_of_node0(d0, n_defs, up, ovf);
    uint end = b + size[b];
    if (d == NONE) {
        // Nothing resolves: zero records.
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
    device uint4* lcl = locals + loc0;
    Scope sc; sc.nb = 0; sc.nl = 0;
    uint nested_until = 0u;   // inside a nested item (its header): no locals of this body, no new bindings
    uint nested_def = NONE;   // ... and that item's generics are the ones in scope there
    bool nested_binds = true; // the nested item's parameters are bindings (a fn with a body)
    uint self_node = NONE;    // the `self` parameter of the owner fn
    NameCache nc;
    for (uint q = 0; q < NAME_CACHE; q++) nc.key[q] = uint4(NONE);

    // Items and `use`s of the blocks around the owner (a nested fn sees them, not the locals).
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
        for (uint r = na; r > 0u; r--) sc.blocks[sc.nb++] = anc[r - 1u];   // at most BODY_BLOCKS
    }

    // The patterns of the owner fn's parameters: their bindings are visible in the whole body, their paths resolve in
    // the owner's scope.
    if (kind_of(head[up]) == K_FN) {
        uint params = find_child(a, up, K_PARAMS, ovf);
        if (params != NONE) {
            uint pend = params + size[params];
            uint sp0 = params + 1u;
            if (sp0 < pend && kind_of(head[sp0]) == K_SELF_PARAM) self_node = sp0;
            uint fp = 0u;
            for (uint pr = params + 1u; pr < pend; pr += size[pr]) {
                if (!rtake(ovf, ++fp > FUEL_KIDS)) break;
                if (kind_of(head[pr]) != K_PARAM) continue;
                uint pat = param_pattern(a, pr, ovf);
                if (pat == NONE) continue;
                uint pe = pat + size[pat];
                uint fq = 0u;
                for (uint i = pat; i < pe; i++) {
                    if (!rtake(ovf, ++fq > FUEL_KIDS)) break;
                    uint k = kind_of(head[i]);
                    if (!gets_record(head, i, k)) continue;
                    PathOut o;
                    if (k == K_PAT_IDENT || k == K_PAT_FIELD) {
                        uint name = payload[i];
                        if (name != NONE && name != SYM_UNDERSCORE) {
                            if (!add_local(lcl, lcap, sc, name, i, 0u, end, 0u, ovf)) st |= BST_LOCALS;
                            o.res = res_make(RC_LOCAL, i); o.rest = 0u; o.flags = 0u;
                        } else {
                            o.res = res_make(RC_ERR, 0u); o.rest = 0u; o.flags = PF_UNRESOLVED;
                        }
                    } else {
                        Words wd;
                        node_words(t, a, i, k, cr, tok_ctx, ctx_crate, hy, wd, ovf);
                        o = resolve_words(t, a, d0, n_defs, wd, 0u, nc, sc.blocks, sc.nb, d, d, m, cr, ed, tok_ctx,
                                          ctx_crate, hy, ovf);
                    }
                    if (o.rest > PF_REST_MASK) o.rest = PF_REST_MASK;
                    if (out < out_end) bout[out++] = uint4(i, o.res, o.flags | o.rest, 0u); else st |= BST_OUT;
                }
            }
        }
    }

    uint fw = 0u;
    for (uint i = b + 1u; i < end; i++) {
        if (!rtake(ovf, ++fw > FUEL_WALK)) break;
        uint h = head[i];
        uint k = kind_of(h);
        uint fl = flags_of(h);
        if (k == K_FN_BODY || k == K_CONST_INIT) { i += size[i] - 1u; continue; }
        while (sc.nb > 0u && i >= sc.blocks[sc.nb - 1u].x + size[sc.blocks[sc.nb - 1u].x]) sc.nb--;
        // Locals whose scope ended are never found again: off the top of the slice (fewer steps for every scan).
        uint fe = 0u;
        while (sc.nl > 0u && lcl[sc.nl - 1u].w <= i) {
            if (!rtake(ovf, ++fe > FUEL_LOCALS)) break;
            sc.nl--;
        }
        if (is_def_kind(k) && k != K_TYPE_PARAM && k != K_CONST_PARAM && k != K_FIELD && k != K_VARIANT && k != K_MACRO_RULES) {
            nested_until = max(nested_until, i + size[i]);
            nested_def = def_of_node0(d0, n_defs, i, ovf);
            nested_binds = (k == K_FN) ? ((fl & A_F_HAS_BODY) != 0u) : false;
        }
        bool nested = i < nested_until;
        uint dd = (nested && nested_def != NONE) ? nested_def : d;   // the def whose generics are in scope
        if (k == K_E_BLOCK) {
            uint bm = block_scope_mask(a, i, ovf);
            if (bm != 0u) {
                if (sc.nb < BODY_BLOCKS) sc.blocks[sc.nb++] = uint2(i, bm); else st |= BST_BLOCKS;
            }
            continue;
        }
        if (!gets_record(head, i, k)) continue;

        // A `use` leaf of a block: what it imports (body preparation takes the traits it brings into scope). One in a
        // module declared inside the body would resolve in that module, which this thread does not track.
        if (k == K_USE_TREE) {
            PathOut o;
            if (nested) {
                o.res = res_make(RC_ERR, 0u); o.rest = 0u; o.flags = PF_UNRESOLVED;
            } else {
                o = use_leaf_res(t, a, d0, n_defs, i, sc.blocks, sc.nb, d, m, cr, ed, tok_ctx, ctx_crate, hy, ovf);
            }
            if (o.rest > PF_REST_MASK) o.rest = PF_REST_MASK;
            if (out < out_end) bout[out++] = uint4(i, o.res, o.flags | o.rest, 0u); else st |= BST_OUT;
            continue;
        }

        // 1. The segment words; locals for the first segment, then the scopes around (`resolve_words`).
        Words wd;
        node_words(t, a, i, k, cr, tok_ctx, ctx_crate, hy, wd, ovf);
        bool pbc = wd.pbc;
        uint w0 = (wd.cnt > 0u) ? wd.sw[0] : NONE;
        PathOut o;
        if (k == K_E_PATH && wd.cnt == 1u && w0 == SEG_SELF_MOD && self_node != NONE && !nested) {
            o.res = res_make(RC_LOCAL, self_node); o.rest = 0u; o.flags = 0u;
        } else {
            uint first = 0u;
            if (!wd.qself && wd.cnt > 0u && w0 < SEG_SPECIAL) {
                uint ns0 = (wd.cnt == 1u) ? wd.ns_last : NS_TYPE;
                if (ns0 == NS_VALUE && !nested && !(k == K_PAT_IDENT && !pbc)) {
                    uint fl_ = 0u;
                    for (uint r = sc.nl; r > 0u && first == 0u; r--) {
                        if (!rtake(ovf, ++fl_ > FUEL_LOCALS)) break;
                        uint4 l = lcl[r - 1u];
                        if (l.x == w0 && l.z <= i && i < l.w && same_local_ctx(a, l.y, l.z, i, tok_ctx, ctx_crate, hy, P.n_ctx))
                            first = res_make(RC_LOCAL, l.y);
                    }
                }
            }
            // A nested item in a module declared in the body: that module's scope, no blocks (`module_scope`).
            uint mmd = m, nbd = sc.nb;
            if (nested && nested_def != NONE) {
                uint dm = t.d1[nested_def].x;
                if (dm != NONE && dm != m) { mmd = dm; nbd = 0u; }
            }
            o = resolve_words(t, a, d0, n_defs, wd, first, nc, sc.blocks, nbd, d, dd, mmd, cr, ed, tok_ctx, ctx_crate,
                              hy, ovf);
            o = def_site(t, a, d0, n_defs, crates, wd, i, k, dd, mmd, tok_ctx, ctx_crate, hy, P.n_ctx, o, ovf);
        }
        // 2. Bindings: an identifier pattern is a fresh binding unless it names a constant or a unit constructor.
        if (k == K_PAT_IDENT || k == K_PAT_FIELD) {
            bool is_const = false;
            if (res_class(o.res) == RC_DEF && o.rest == 0u && k == K_PAT_IDENT && pbc) {
                uint4 dr = d0[res_payload(o.res)];
                uint dk_ = def_kind_of(dr);
                is_const = (dk_ == DK_CONST || dk_ == DK_CONST_PARAM || dk_ == DK_VARIANT || dk_ == DK_STRUCT)
                    && (dk_ == DK_CONST || dk_ == DK_CONST_PARAM || (def_attrs_of(dr) & DA_HAS_CTOR) != 0u);
            }
            uint name = payload[i];
            if (!is_const && name != SYM_UNDERSCORE && nested && nested_binds) {
                // A parameter of a nested fn: a binding of that item (its own body thread sees it as a local).
                o.res = res_make(RC_LOCAL, i); o.rest = 0u; o.flags = 0u;
            }
            if (!is_const && name != SYM_UNDERSCORE && !nested) {
                o.res = res_make(RC_LOCAL, i); o.rest = 0u; o.flags = 0u;
                uint vf, se;
                binding_scope(a, b, i, end, vf, se, ovf);
                // Alternatives of an or-pattern bind the same name once (with its syntax context: two `x`s of
                // different macros in one pattern are two bindings).
                bool dup = false;
                uint fd = 0u;
                uint nc = name_ctx(a, i, tok_ctx, hy);
                for (uint r = sc.nl; r > 0u; r--) {
                    if (!rtake(ovf, ++fd > FUEL_LOCALS)) break;
                    uint4 l = lcl[r - 1u];
                    if (l.x == name && l.z == vf && l.w == se && name_ctx(a, l.y, tok_ctx, hy) == nc) {
                        dup = true;
                        o.res = res_make(RC_LOCAL, l.y);
                        break;
                    }
                }
                if (!dup && !add_local(lcl, lcap, sc, name, i, vf, se, i, ovf)) st |= BST_LOCALS;
            }
        }
        if (o.rest > PF_REST_MASK) o.rest = PF_REST_MASK;
        if (out < out_end) bout[out++] = uint4(i, o.res, o.flags | o.rest, 0u); else st |= BST_OUT;
    }
    // Records the walk did not reach (it ran out of fuel) are zero.
    for (uint r = out; r < out_end; r++) {
        if (!rtake(ovf, false)) break;
        bout[r] = uint4(0u);
    }
    bout[out_cap + bi] = uint4(st | status_of(ovf), 0u, 0u, 0u);
}

// Body path records into the header path table: a record whose node is a type path or a trait bound (paths in the
// headers of items declared inside bodies, and type paths of the bodies themselves) replaces the `IN_BODY`
// placeholder `resolve_headers` left for it. `pnode` is in arena order, so a binary search finds the node.
kernel void res_body_merge(
    device const uint*  head   [[buffer(0)]],
    device const uint4* bout   [[buffer(1)]],
    device const uint*  pnode  [[buffer(2)]],
    device uint*        pres   [[buffer(3)]],
    device uint*        pflags [[buffer(4)]],
    device const uint*  counts [[buffer(5)]],   // counts[SLOT_PATHS]
    constant uint&      total  [[buffer(6)]],   // number of records
    device atomic_uint* pool   [[buffer(7)]],
    constant uint&      base   [[buffer(8)]],   // first record of this part
    uint tid [[thread_position_in_grid]]
) {
    uint r = base + tid;
    if (r >= total) return;
    uint4 rec = bout[r];
    uint k = kind_of(head[rec.x]);
    if (k != K_TY_PATH && k != K_TRAIT_BOUND) return;
    if (!fuel_alive(pool)) return;
    RFuel ovf = rfuel(pool, RES_CAP_MERGE);
    uint np = counts[SLOT_PATHS];
    uint p = lower_bound_u32(pnode, np, rec.x, ovf);
    if (p < np && pnode[p] == rec.x && (pflags[p] & PF_IN_BODY) != 0u) {
        pres[p] = rec.y;
        pflags[p] = rec.z;
    }
}
