// Typed results: one thread per node of a finished chunk resolves its type and its pattern type under the chunk's
// final variables, without making types (gpu/resolve.rs, `resolve_node`, is the twin). UNSET sends the node to the
// CPU path. Reads past a table (a type the delta does not hold yet) also give UNSET.

struct RGlob {
    uint chunk, n_base;
};

// The entry of `t`; sets `bad` when `t` is out of range (`View::ent`).
inline uint4 r_ent(thread Cx& c, uint t) {
    return ent(c, t);
}

inline uint resolve_node(thread Cx& c, uint t, bool expr) {
    if (t == UNSET || (t & CONST_TAG) != 0u) return UNSET;
    uint4 e = r_ent(c, t);
    if (c.bad) return UNSET;
    uint x = t;
    if ((e.w & TF_HAS_INFER) != 0u) {
        bool unbound = false;
        uint4 cur = e;
        for (uint i = 0u; i < RESOLVE_CHAIN; i++) {
            if (cur.x != TK_INFER) break;
            uint b = cur.y < c.n_vars ? c.ivar[cur.y] : UNSET;
            if (b == UNSET) {
                unbound = true;
                break;
            }
            x = b;
            cur = r_ent(c, x);
            if (c.bad) return UNSET;
        }
        if ((x & CONST_TAG) != 0u || !(unbound || (x != t && (cur.w & TF_HAS_INFER) == 0u))) return UNSET;
    }
    uint4 f = r_ent(c, x);
    if (c.bad) return UNSET;
    if ((expr && f.x == TK_NEVER) || (f.w & TF_HAS_PROJ) != 0u) return UNSET;
    return x;
}

kernel void chk_resolve(device const uint4* eb [[buffer(0)]],
                        device const uint4* ed [[buffer(1)]],
                        device const uint* ivar [[buffer(2)]],
                        device const uint* ty [[buffer(3)]],
                        device const uint* pexp [[buffer(4)]],
                        device const Chunk* chunks [[buffer(5)]],
                        constant RGlob& G [[buffer(6)]],
                        device uint* out_ty [[buffer(7)]],
                        device uint* out_pe [[buffer(8)]],
                        uint tid [[thread_position_in_grid]]) {
    Chunk ch = chunks[G.chunk];
    if (tid >= ch.n_nodes) return;
    uint g = ch.node_off + tid;
    Cx c;
    c.eb = eb;
    c.ed = ed;
    c.pb = nullptr;
    c.pd = nullptr;
    c.ivar = ivar + ch.var_off;
    c.n_base = G.n_base;
    c.pool_blen = 0u;
    c.n_delta = ch.n_delta;
    c.pool_dlen = 0u;
    c.n_vars = ch.n_vars;
    c.bad = false;
    c.iters = 0u;
    out_ty[g] = resolve_node(c, ty[g], true);
    c.bad = false;
    out_pe[g] = resolve_node(c, pexp[g], false);
}
