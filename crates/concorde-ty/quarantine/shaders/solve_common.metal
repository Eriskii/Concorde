// Shared by the solver libraries (after the generated header): buffer parameter lists, goal table lookup, type helpers.
//
// Goal = (k0, k1, k2, k3) = (op << 24 | def, x, y, z), see `solve/consts.rs`. A goal's state is NEW (0, never
// stepped), ACTIVE (1) or DONE (2); results are `gres` (status | candidate kind | flags in word 0, then three result
// words). A step reads the snapshot of the other goals (`gst`, `gres` of DONE goals) and writes only its own `gst2`
// entry, requests and result words; `sv_commit` publishes `gst2` at the end of the round, so a goal finishes in the
// same round whatever the thread timing.

#define EMPTY_REF 0xFFFFFFFFu
#define NEWBIT 0x80000000u
#define NO_REQ 0xFFFFFFFFu

#define ST_NEW 0u
#define ST_ACTIVE 1u
#define ST_DONE 2u





#define LW 48u        // words of a list row in `lsc` (>= MAXE + slack)

// Overflow / status bits in ctl[2].
#define CTL_GOALS_FULL 1u
#define CTL_PROBE 2u
#define CTL_REQ 4u
#define CTL_LIST 8u
#define CTL_CAND 16u
#define CTL_SLOTS 32u

struct SP {
    uint n_tent;    // trait impl entries
    uint n_aent;    // assoc entries
    uint n_defs;
    uint n_impls;
    uint goal_cap;
    uint tab_mask;
    uint n_envs;
    uint flags;
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
    uint langd[32]; // DefId of lang item k + 1 (NONE if absent)
};

#define TABS_PARAMS \
    device const uint4* ents [[buffer(0)]], \
    device const uint* pool [[buffer(1)]], \
    device const uint4* irec0 [[buffer(2)]], \
    device const uint4* irec1 [[buffer(3)]], \
    device const uint4* tent [[buffer(4)]], \
    device const uint4* tseg [[buffer(5)]], \
    device const uint* spec [[buffer(6)]], \
    device const uint4* d0 [[buffer(7)]], \
    device const uint4* dx [[buffer(8)]], \
    device const uint4* dy [[buffer(9)]], \
    device const uint4* aent [[buffer(10)]], \
    device const uint4* prow0 [[buffer(11)]], \
    device const uint* psort [[buffer(12)]], \
    constant SP& sp [[buffer(13)]]

#define GOAL_PARAMS \
    device const uint4* gk [[buffer(14)]], \
    device const uint* gst [[buffer(15)]], \
    device uint4* gres [[buffer(16)]], \
    device uint4* gaux [[buffer(17)]], \
    device const uint* gtab [[buffer(18)]]

#define ROUND_PARAMS \
    device uint* gst2 [[buffer(19)]], \
    device const uint* act [[buffer(20)]], \
    device uint4* rq [[buffer(21)]], \
    device uint* nreq [[buffer(22)]], \
    device uint2* lreq [[buffer(23)]], \
    device uint* lsc [[buffer(24)]], \
    device uint4* treq [[buffer(25)]], \
    device uint* mode [[buffer(26)]], \
    device atomic_uint* ctl [[buffer(27)]]

// mode bits per active index: 1 list request, 2 type request, 4 patch treq.y with the list id, 8 patch treq.z with
// the list id; bits 8..9: the word of gres that receives the final value (the type id if bit 2 else the list id).
#define M_LIST 1u
#define M_TYPE 2u
#define M_PATCH_A 4u
#define M_PATCH_B 8u
#define M_DST(w) ((w) << 8)

inline uint mix1(uint h, uint v) {
    h ^= v;
    h *= 0x9E3779B1u;
    h ^= h >> 15;
    h *= 0x85EBCA77u;
    h ^= h >> 13;
    return h;
}

inline uint hash_key(uint4 k) { return mix1(mix1(mix1(mix1(0x2468ACEu, k.x), k.y), k.z), k.w); }

inline uint key0(uint op, uint def) { return (op << 24) | (def & 0xFFFFFFu); }

// The goal with key `k` (finalized goals only), or NONE.
inline uint find_goal(device const uint4* gk, device const uint* gtab, constant SP& sp, uint4 k) {
    uint s = hash_key(k) & sp.tab_mask;
    for (uint probe = 0u; probe < 256u; probe++) {  // load factor <= 1/4: a longer run is a full table, reported by the inserts
        uint cur = gtab[s];
        if (cur == EMPTY_REF) return NONE;
        if ((cur & NEWBIT) == 0u) {
            uint4 c = gk[cur];
            if (c.x == k.x && c.y == k.y && c.z == k.z && c.w == k.w) return cur;
        }
        s = (s + 1u) & sp.tab_mask;
    }
    return NONE;
}

// Queues a child request (key) in this step's slots; false when the slots are full.
inline bool push_req(device uint4* rq, device uint* nreq, uint i, uint4 k) {
    uint c = nreq[i];
    if (c >= R_SLOTS) return false;
    rq[i * R_SLOTS + c] = k;
    nreq[i] = c + 1u;
    return true;
}

inline uint own_ty_flags(uint kind) {
    switch (kind) {
        case TK_PARAM: return TF_HAS_PARAM;
        case TK_ALIAS_PROJ: return TF_HAS_PROJ;
        case TK_ERROR: return TF_HAS_ERROR;
        case TK_INFER: return TF_HAS_INFER;
        case TK_ALIAS_OPAQUE: return TF_HAS_OPAQUE;
        case TK_ALIAS_FREE: return TF_HAS_FREE_ALIAS;
        default: return 0u;
    }
}

// Flags of a list element: a type id, or a tagged const.
inline uint eflags(device const uint4* ents, device const uint* pool, uint e) {
    if (e == UNSET || e == 0u) return 0u;
    if ((e & CONST_TAG) != 0u) {
        uint c = e & ~CONST_TAG;
        uint ck = pool[c];
        if (ck == CK_PARAM || ck == CK_UNEVAL) return TF_HAS_PARAM;
        if (ck == CK_ERROR) return TF_HAS_ERROR | (pool[c + 1u] != 0u ? TF_HAS_UNSUPPORTED : 0u);
        return 0u;
    }
    return ents[e].w;
}

// Whether element `i` (of `n`) of a list with `layout` is a type or const (not a def, count or header word).
inline bool slot_is_ty(device const uint* pool, uint l, uint layout, uint i) {
    if (layout == 0u) return true;
    if (layout == 1u) return i != 0u;
    uint na = pool[l + 1u];
    uint p = 2u + na;
    uint nargs = pool[l + p];
    if (i > p && i <= p + nargs) return true;
    uint q = p + 1u + nargs;
    return i > q && (((i - q - 1u) & 1u) == 1u);
}

// Result status of a DONE goal.
inline uint rs_of(uint4 r) { return r.x & 0xFFu; }

inline void fin_imm(device uint4* gres, device uint* gst2, uint g, uint status, uint v) {
    gres[g] = uint4(status, v, 0u, 0u);
    gst2[g] = ST_DONE;
}

inline void fin_err(device uint4* gres, device uint* gst2, uint g, uint why) {
    gres[g] = uint4(RS_ERR | (why << RF_WHY_SHIFT), 0u, 0u, 0u);
    gst2[g] = ST_DONE;
}

inline uint arg_of(device const uint* pool, uint args, uint idx) {
    uint an = pool[args - 1u];
    return idx < an ? pool[args + idx] : TY_ERROR;
}


// Result of looking a child goal up: 0 = requested or running (return and wait), 1 = done (value in `v`),
// 2 = no solution, 3 = error. `st` accumulates AMBIG.
inline uint child_value(
    device const uint4* gk, device const uint* gst, device const uint4* gres, device const uint* gtab,
    constant SP& sp, device uint4* rq, device uint* nreq, uint i, uint4 key, thread uint& v, thread uint& st
) {
    uint c = find_goal(gk, gtab, sp, key);
    if (c == NONE) { push_req(rq, nreq, i, key); return 0u; }
    if (gst[c] != ST_DONE) return 0u;
    uint4 cr = gres[c];
    uint s = rs_of(cr);
    if (s == RS_NO) return 2u;
    if (s == RS_ERR) return 3u;
    if (s == RS_AMBIG) st = RS_AMBIG;
    v = cr.y;
    return 1u;
}


inline bool list_has(device const uint4* ents, device const uint* pool, uint l, uint flag) {
    uint n = pool[l - 1u];
    for (uint j = 0u; j < n; j++) if ((eflags(ents, pool, pool[l + j]) & flag) != 0u) return true;
    return false;
}

// Bit mask of the PARAM indices (< 32) a type or tagged const mentions.
inline uint mask_ty(device const uint4* ents, device const uint* pool, uint t) {
    uint st[48];
    uint top = 0u, m = 0u;
    st[top++] = t;
    for (uint guard = 0u; guard < 512u && top > 0u; guard++) {
        uint x = st[--top];
        if (x == UNSET || x == 0u) continue;
        if ((x & CONST_TAG) != 0u) {
            uint c = x & ~CONST_TAG;
            if (pool[c] == CK_PARAM) m |= 1u << min(pool[c + 1u], 31u);
            continue;
        }
        uint4 e = ents[x];
        if ((e.w & TF_HAS_PARAM) == 0u) continue;
        if (e.x == TK_PARAM) { m |= 1u << min(e.y, 31u); continue; }
        switch (e.x) {
            case TK_SLICE: case TK_PTR_CONST: case TK_PTR_MUT: case TK_REF: case TK_REF_MUT:
                if (top < 48u) st[top++] = e.y;
                break;
            case TK_ARRAY:
                if (top + 2u <= 48u) { st[top++] = e.y; st[top++] = CONST_TAG | e.z; }
                break;
            default: {
                bool first = (e.x == TK_TUPLE || e.x == TK_FN_PTR || e.x == TK_DYN);
                uint l = first ? e.y : e.z;
                uint lay = e.x == TK_FN_PTR ? 1u : (e.x == TK_DYN ? 2u : 0u);
                uint nn = pool[l - 1u];
                for (uint j = 0u; j < nn && top < 48u; j++) if (slot_is_ty(pool, l, lay, j)) st[top++] = pool[l + j];
            }
        }
    }
    return m;
}

// Instantiates a predicate list: substitute `blist` (if it mentions parameters), then normalize (if it mentions
// aliases). 0 = waiting (requests queued), 1 = ready (`out`), 2 = failed.
inline uint inst_list(
    device const uint4* ents, device const uint* pool, device const uint4* gk, device const uint* gst,
    device const uint4* gres, device const uint* gtab, constant SP& sp, device uint4* rq, device uint* nreq, uint i,
    uint l, uint blist, uint env, thread uint& out
) {
    uint cur = l, st = RS_OK;
    if (list_has(ents, pool, cur, TF_HAS_PARAM)) {
        uint c = child_value(gk, gst, gres, gtab, sp, rq, nreq, i, uint4(key0(OP_SUBST_LIST, 0u), cur, blist, 0u), cur, st);
        if (c != 1u) return c;
    }
    if (list_has(ents, pool, cur, TF_HAS_PROJ)) {
        uint c = child_value(gk, gst, gres, gtab, sp, rq, nreq, i, uint4(key0(OP_NORM_LIST, 0u), cur, env, 0u), cur, st);
        if (c != 1u) return c;
    }
    out = cur;
    return 1u;
}
