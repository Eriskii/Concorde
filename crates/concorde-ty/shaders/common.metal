// Helpers shared by the concorde-ty libraries (after the generated header: AST kinds, Res classes, TK_*, TF_*, ...).

#define TG 256u
#define NO_REQ 0xFFFFFFFFu
#define LK 32u  // width of a list row (mirrors `LK` in lib.rs)
#define TOK_IDENT 0u
#define TOK_LIT_INT 2u
#define TOK_LIT_STR 6u
#define TOK_PUNCT 12u

inline uint kind_of(uint h) { return h & 0xFFFFu; }
inline uint flags_of(uint h) { return h >> 16; }
inline bool is_ty_kind(uint k) { return k >= K_TY_PATH && k <= K_TY_TYPEOF; }

inline uint res_class(uint r) { return r >> RES_SHIFT; }
inline uint res_payload(uint r) { return r & RES_MASK; }

// Steps up the parent chain of one node (GPU safety rule 0: the deepest node of the std graph with every body in
// the arena is 56 deep; `concorde-resolve` uses the same budget) and the status word that counts walks that ran out.
#define TY_FUEL_UP 1024u
#define TY_ST_FUEL 7u

// True unless the node or one of its ancestors is stripped (`dead` is per node, nonzero = stripped). A walk that runs
// out of fuel sets `ovf` and counts as stripped.
inline bool node_alive(device const uint* dead, device const uint* parent, uint i, uint has_dead, thread uint& ovf) {
    if (has_dead == 0u) return true;
    uint n = i;
    for (uint f = 0u;; f++) {
        if (f >= TY_FUEL_UP) { ovf = 1u; return false; }
        if (dead[n] != 0u) return false;
        uint p = parent[n];
        if (p == NONE) return true;
        n = p;
    }
}

// First child of kind `kind` of node n, or NONE.
inline uint find_child(device const uint* head, device const uint* size, uint n, uint kind) {
    uint c = n + 1u, end = n + size[n];
    while (c < end) {
        if (kind_of(head[c]) == kind) return c;
        c += size[c];
    }
    return NONE;
}

// Items that own generics (parameters, a `Self` for traits).
inline bool is_owner_kind(uint k) {
    return k == K_STRUCT || k == K_UNION || k == K_ENUM || k == K_TRAIT || k == K_IMPL || k == K_TYPE_ALIAS ||
           k == K_FN || k == K_CONST;
}

// The trait or impl an associated item sits in (its generics come first), or NONE.
inline uint parent_owner(device const uint* head, device const uint* parent, uint n) {
    uint p = parent[n];
    if (p == NONE || kind_of(head[p]) != K_ITEM_LIST) return NONE;
    uint q = parent[p];
    if (q == NONE) return NONE;
    uint k = kind_of(head[q]);
    return (k == K_TRAIT || k == K_IMPL) ? q : NONE;
}

// Number of own generic parameters (lifetimes are erased): type and const parameters, `Self` of a trait, and the
// synthetic parameters of `impl Trait` in argument position.
inline uint own_count(device const uint* head, device const uint* size, uint n) {
    uint k = kind_of(head[n]);
    uint cnt = (k == K_TRAIT) ? 1u : 0u;
    uint g = find_child(head, size, n, K_GENERICS);
    if (g != NONE) {
        uint c = g + 1u, end = g + size[g];
        while (c < end) {
            uint ck = kind_of(head[c]);
            if (ck == K_TYPE_PARAM || ck == K_CONST_PARAM) cnt++;
            c += size[c];
        }
    }
    if (k == K_FN) {
        uint pr = find_child(head, size, n, K_PARAMS);
        if (pr != NONE) {
            for (uint i = pr + 1u; i < pr + size[pr]; i++) {
                if (kind_of(head[i]) == K_TY_IMPL) cnt++;
            }
        }
    }
    return cnt;
}

// Number of explicit own parameters (without the synthetic ones and `Self`).
inline uint explicit_count(device const uint* head, device const uint* size, uint n) {
    uint cnt = 0u;
    uint g = find_child(head, size, n, K_GENERICS);
    if (g != NONE) {
        uint c = g + 1u, end = g + size[g];
        while (c < end) {
            uint ck = kind_of(head[c]);
            if (ck == K_TYPE_PARAM || ck == K_CONST_PARAM) cnt++;
            c += size[c];
        }
    }
    return cnt;
}

// The enclosing item that owns the generics `n` sees: the node itself for owner kinds, the ADT for a variant or
// field, the trait or impl for the associated items' own generics are found through `parent_owner`. NONE if none.
inline uint enclosing_owner(device const uint* head, device const uint* parent, uint n) {
    uint cur = n;
    while (cur != NONE) {
        uint k = kind_of(head[cur]);
        if (is_owner_kind(k)) return cur;
        if (k == K_FILE || k == K_MOD) return NONE;
        cur = parent[cur];
    }
    return NONE;
}

// Primitive type id of `PRIM_NAMES[i]`: i8..isize (0..5), u8..usize (6..11), f16..f128 (12..15), bool, char, str.
inline uint prim_ty(uint i) {
    if (i < 6u) return TY_INT0 + i;
    if (i < 12u) return TY_UINT0 + (i - 6u);
    if (i < 16u) return TY_FLOAT0 + (i - 12u);
    return i == 16u ? TY_BOOL : (i == 17u ? TY_CHAR : TY_STR);
}

struct PrepParams { uint has_dead; uint n_nodes; uint pad0; uint pad1; };

inline uint last_child(device const uint* head, device const uint* size, uint n) {
    uint c = n + 1u, end = n + size[n], last = NONE;
    while (c < end) { last = c; c += size[c]; }
    return last;
}
