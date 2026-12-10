// The snapshot a T4 item kernel reads (mirrors gpu/tys.rs Snap and gpu/flat.rs), the child walks, `field_ty`, and
// the item kernel prologue. Shared by check_rules / check_field / check_pat.

// Node words (gpu/flat.rs FlatAst, 10 per node) and def words (4 per def).
#define N_KIND 0u
#define N_FLAGS 1u
#define N_PAYLOAD 2u
#define N_SIZE 3u
#define N_PARENT 4u
#define N_RES 5u
#define N_REST 6u
#define N_LIT 7u
#define N_LITVAL 8u
#define N_LITTY 9u

struct Item {
    uint kind, body, node, a, b, c;
};

struct Rx {
    Cx c;
    device const uint* ty;
    device const uint* pexp;
    device const uchar* bm;
    device const uint* ast;
    device const uint* defs;
    device const uint* fs;
    device const uint* fld;
    device const uint* body_ret;
    uint n_nodes, n_bodies, n_defs, n_fs, n_fld, option, result, boxed, phase;
};

inline uint nd(thread Rx& r, uint g, uint w) {
    if (g < r.n_nodes) return r.ast[g * 10u + w];
    r.c.bad = true;
    return 0u;
}
inline uint ty_at(thread Rx& r, uint g) {
    if (g < r.n_nodes) return r.ty[g];
    r.c.bad = true;
    return 0u;
}
inline uint pexp_at(thread Rx& r, uint g) {
    if (g < r.n_nodes) return r.pexp[g];
    r.c.bad = true;
    return 0u;
}
inline uint bm_at(thread Rx& r, uint g) {
    if (g < r.n_nodes) return uint(r.bm[g]);
    r.c.bad = true;
    return 255u;
}
// `Statics::kind` (0 past the table), `adt_of`, and the direct lookups.
inline uint def_kind(thread Rx& r, uint d) { return d < r.n_defs ? r.defs[d * 4u] : 0u; }
inline uint def_name(thread Rx& r, uint d) {
    if (d < r.n_defs) return r.defs[d * 4u + 2u];
    r.c.bad = true;
    return 0u;
}
inline uint def_ty(thread Rx& r, uint d) {
    if (d < r.n_defs) return r.defs[d * 4u + 3u];
    r.c.bad = true;
    return 0u;
}
inline uint adt_of(thread Rx& r, uint d) {
    if (def_kind(r, d) != DK_VARIANT) return d;
    return d < r.n_defs ? r.defs[d * 4u + 1u] : NONE;
}
// Fields of `d`: `fld[lo..hi]`.
inline uint2 fields(thread Rx& r, uint d) {
    if (r.n_fs == 0u || d >= r.n_fs - 1u) return uint2(0u, 0u);
    uint lo = r.fs[d], hi = r.fs[d + 1u];
    if (hi > r.n_fld || lo > hi) {
        r.c.bad = true;
        return uint2(0u, 0u);
    }
    return uint2(lo, hi);
}

// ---- snapshot helpers (gpu/tys.rs Snap) ----------------------------------------------------------------------------

inline uint shallow(thread Rx& r, uint t) {
    if (t == UNSET || (t & CONST_TAG) != 0u) return t;
    for (uint i = 0u; i < FUEL_CHAIN; i++) {
        uint4 e = ent(r.c, t);
        if (e.x != TK_INFER) return t;
        uint b = ivar_at(r.c, e.y);
        if (b == UNSET) return t;
        t = b;
    }
    r.c.bad = true;
    return t;
}
inline bool is_infer(thread Rx& r, uint t) { return kind_of(r.c, t) == TK_INFER; }
// `head`: NONE when the shallow-resolved type is a variable.
inline uint head(thread Rx& r, uint t) {
    uint s = shallow(r, t);
    return is_infer(r, s) ? NONE : s;
}
inline bool is_unresolved_var(thread Rx& r, uint t) {
    uint s = shallow(r, t);
    return is_infer(r, s) && ent(r.c, s).z == 0u;
}
inline uint scalar_kind(thread Rx& r, uint t) {
    uint4 e = ent(r.c, shallow(r, t));
    switch (e.x) {
        case TK_INT:
        case TK_UINT: return 1u;
        case TK_FLOAT: return 2u;
        case TK_BOOL: return 3u;
        case TK_CHAR: return 4u;
        case TK_PTR_CONST:
        case TK_PTR_MUT: return 5u;
        case TK_INFER: return (e.z == 1u || e.z == 2u) ? e.z : 0u;
        default: return 0u;
    }
}
inline bool heads_compatible(thread Rx& r, uint x, uint y) {
    uint4 ex = ent(r.c, x), ey = ent(r.c, y);
    if (ex.x == TK_INFER || ey.x == TK_INFER || ex.x == TK_ERROR || ey.x == TK_ERROR) return true;
    if (ex.x != ey.x) return false;
    switch (ex.x) {
        case TK_ADT:
        case TK_FN_DEF:
        case TK_CLOSURE:
        case TK_FOREIGN:
        case TK_PARAM:
        case TK_INT:
        case TK_UINT:
        case TK_FLOAT: return ex.y == ey.y;
        case TK_TUPLE: return list_len(r.c, ex.y) == list_len(r.c, ey.y);
        default: return true;
    }
}
inline bool is_ref(uint k) { return k == TK_REF || k == TK_REF_MUT; }

// ---- child walks (FlatAst::kids / kid0) -----------------------------------------------------------------------------

struct Kids {
    uint c, end, fuel;
};
inline Kids kids_of(thread Rx& r, uint g) {
    Kids k;
    k.c = g + 1u;
    k.end = g + nd(r, g, N_SIZE);
    k.fuel = FUEL_KIDS;
    return k;
}
// The next non-attribute child, or NONE.
inline uint kids_next(thread Rx& r, thread Kids& k) {
    while (k.c < k.end) {
        if (k.fuel == 0u) {
            r.c.bad = true;
            return NONE;
        }
        k.fuel--;
        uint c = k.c;
        k.c += max(nd(r, c, N_SIZE), 1u);
        if (nd(r, c, N_KIND) != K_ATTR) return c;
    }
    return NONE;
}
inline uint kid0(thread Rx& r, uint g) {
    Kids k = kids_of(r, g);
    return kids_next(r, k);
}
inline uint n_kids(thread Rx& r, uint g) {
    Kids k = kids_of(r, g);
    uint n = 0u;
    while (kids_next(r, k) != NONE) n++;
    return n;
}
inline bool block_has_tail(thread Rx& r, uint g) {
    Kids k = kids_of(r, g);
    uint last = NONE;
    for (uint c = kids_next(r, k); c != NONE; c = kids_next(r, k)) last = c;
    return last != NONE && nd(r, last, N_KIND) == K_STMT_EXPR;
}

// `field_ty`: the substituted, normalized field type when neither interns; NONE otherwise.
inline uint field_ty(thread Rx& r, uint ft, uint args) {
    uint t = ft;
    if (t != 0u && (t & CONST_TAG) == 0u && (ent(r.c, t).w & TF_HAS_PARAM) != 0u) {
        uint4 e = ent(r.c, t);
        if (e.x != TK_PARAM) return NONE;
        if (args != 0u && e.y < list_len(r.c, args)) {
            uint a = elem(r.c, args, e.y);
            if (a != UNSET) t = a;
        }
    }
    if ((t & CONST_TAG) != 0u || (ent(r.c, t).w & TF_HAS_PROJ) != 0u) return NONE;
    return t;
}


// Every item kernel takes the same buffers; each decides only the items of its kinds (the three run back to back over
// one item list, so every record is written by exactly one of them).
#define ITEM_ARGS                                                                                                   \
    device const uint4 *eb [[buffer(0)]], device const uint4 *ed [[buffer(1)]], device const uint *pb [[buffer(2)]], \
        device const uint *pd [[buffer(3)]], device const uint *ivar [[buffer(4)]],                                   \
        device const uint *ty [[buffer(5)]], device const uint *pexp [[buffer(6)]],                                   \
        device const uchar *bm [[buffer(7)]], device const uint *ast [[buffer(8)]],                                   \
        device const uint *defs [[buffer(9)]], device const uint *fs [[buffer(10)]],                                  \
        device const uint *fld [[buffer(11)]], device const uint *body_ret [[buffer(12)]],                            \
        device const uint *items [[buffer(13)]], device const Chunk *chunks [[buffer(14)]],                           \
        constant Glob &G [[buffer(15)]], device uint *outs [[buffer(16)]], uint tid [[thread_position_in_grid]]
#define ITEM_PASS eb, ed, pb, pd, ivar, ty, pexp, bm, ast, defs, fs, fld, body_ret, items, chunks, G, tid

// Reads item `tid` and points `r` at its chunk. False when the item names no chunk of the wave.
inline bool load_item(device const uint4* eb, device const uint4* ed, device const uint* pb, device const uint* pd,
                      device const uint* ivar, device const uint* ty, device const uint* pexp, device const uchar* bm,
                      device const uint* ast, device const uint* defs, device const uint* fs, device const uint* fld,
                      device const uint* body_ret, device const uint* items, device const Chunk* chunks,
                      constant Glob& G, uint tid, thread Rx& r, thread Item& p) {
    device const uint* it = items + tid * 8u;
    uint ci = it[6];
    if (ci >= G.n_chunks) return false;
    Chunk ch = chunks[ci];
    p.kind = it[0];
    p.body = it[1];
    p.node = it[2];
    p.a = it[3];
    p.b = it[4];
    p.c = it[5];
    r.c.eb = eb;
    r.c.ed = ed + ch.ent_off;
    r.c.pb = pb;
    r.c.pd = pd + ch.pool_off;
    r.c.ivar = ivar + ch.var_off;
    r.c.n_base = G.n_base;
    r.c.pool_blen = G.pool_blen;
    r.c.n_delta = ch.n_delta;
    r.c.pool_dlen = ch.pool_dlen;
    r.c.n_vars = ch.n_vars;
    r.c.bad = false;
    r.c.iters = 0u;
    r.ty = ty + ch.node_off;
    r.pexp = pexp + ch.node_off;
    r.bm = bm + ch.node_off;
    r.ast = ast + ch.node_off * 10u;
    r.defs = defs;
    r.fs = fs;
    r.fld = fld;
    r.body_ret = body_ret + ch.body_off;
    r.n_nodes = ch.n_nodes;
    r.n_bodies = ch.n_bodies;
    r.n_defs = G.n_defs;
    r.n_fs = G.n_fs;
    r.n_fld = G.n_fld;
    r.option = G.option;
    r.result = G.result;
    r.boxed = G.boxed;
    r.phase = ch.phase;
    return true;
}

inline device uint* clear_record(device uint* outs, uint tid) {
    device uint* o = outs + tid * OUT_WORDS;
    for (uint i = 0u; i < OUT_WORDS; i++) o[i] = 0u;
    return o;
}

#define ITEM_BODY(rule)                     \
    device uint* o = clear_record(outs, tid); \
    Rx r;                                   \
    Item p;                                 \
    if (!load_item(ITEM_PASS, r, p)) {      \
        o_cpu(o);                           \
        return;                             \
    }                                       \
    rule;                                   \
    if (r.c.bad) o_cpu(o);
