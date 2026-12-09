// Header unification: a pattern (an impl's trait ref, with PARAM types standing for the impl's generic parameters)
// against a target (the goal's arguments, which may contain inference variables). No type is created: the parameters
// bind to subtrees of the target (existing ids). Iterative with an explicit stack of (pattern, target) pairs.
//
// Result: 0 = no match, 1 = match, 2 = match if the target's inference variables are suitably chosen (ambiguous).
// `rigid`: parameters in the pattern are ordinary types (where-clause matching), nothing binds.

#define U_STACK 96u

struct UCtx {
    device const uint4* ents;
    device const uint* pool;
};

inline uint unify_lists(thread const UCtx& c, uint pat, uint tgt, thread uint* binds, bool rigid) {
    device const uint* pool = c.pool;
    device const uint4* ents = c.ents;
    if (pat == 0u || tgt == 0u || pool[pat - 1u] != pool[tgt - 1u]) return 0u;
    uint sp[U_STACK], st[U_STACK];
    uint top = 0u;
    uint len = pool[pat - 1u];
    if (len > U_STACK) return 0u;
    for (uint k = 0u; k < len; k++) { sp[top] = pool[pat + k]; st[top] = pool[tgt + k]; top++; }
    bool amb = false;
    for (uint guard = 0u; guard < 1024u && top > 0u; guard++) {
        top--;
        uint p = sp[top], t = st[top];
        if (p == t) continue;
        if (p == UNSET || t == UNSET) return 0u;
        if (((p ^ t) & CONST_TAG) != 0u) return 0u;
        if ((p & CONST_TAG) != 0u) {
            uint pc = p & ~CONST_TAG;
            if (!rigid && pool[pc] == CK_PARAM) {
                uint idx = pool[pc + 1u];
                if (idx >= MAXP) return 0u;
                if (binds[idx] == UNSET) binds[idx] = t;
                else if (binds[idx] != t) return 0u;
                continue;
            }
            uint tc = t & ~CONST_TAG;
            if (pool[tc] == CK_ERROR || pool[pc] == CK_ERROR) continue;
            return 0u;
        }
        uint4 pe = ents[p], te = ents[t];
        if (pe.x == TK_PARAM && !rigid) {
            if (pe.y >= MAXP) return 0u;
            uint cur = binds[pe.y];
            if (cur == UNSET) { binds[pe.y] = t; continue; }
            if (cur == t) continue;
            if ((ents[cur].w & TF_HAS_INFER) != 0u || (te.w & TF_HAS_INFER) != 0u) { amb = true; continue; }
            return 0u;
        }
        if (te.x == TK_INFER || pe.x == TK_INFER) { amb = true; continue; }
        if ((pe.w & TF_HAS_PROJ) != 0u || (te.w & TF_HAS_PROJ) != 0u) {
            // Aliases in a header: decided by normalization, which this step does not do.
            if (pe.x != te.x) { amb = true; continue; }
        }
        if (pe.x != te.x) return 0u;
        if ((pe.w & (TF_HAS_PARAM | TF_HAS_INFER | TF_HAS_PROJ)) == 0u && (te.w & TF_HAS_INFER) == 0u) return 0u;
        switch (pe.x) {
            case TK_SLICE: case TK_PTR_CONST: case TK_PTR_MUT: case TK_REF: case TK_REF_MUT:
                if (top >= U_STACK) return 0u;
                sp[top] = pe.y; st[top] = te.y; top++;
                break;
            case TK_ARRAY:
                if (top + 2u > U_STACK) return 0u;
                sp[top] = pe.y; st[top] = te.y; top++;
                sp[top] = CONST_TAG | pe.z; st[top] = CONST_TAG | te.z; top++;
                break;
            case TK_TUPLE: case TK_FN_PTR: case TK_ADT: case TK_FN_DEF: case TK_CLOSURE: case TK_ALIAS_PROJ: case TK_DYN: {
                bool first_list = (pe.x == TK_TUPLE || pe.x == TK_FN_PTR || pe.x == TK_DYN);
                uint pl = first_list ? pe.y : pe.z;
                uint tl = first_list ? te.y : te.z;
                if (!first_list && pe.y != te.y) return 0u;
                uint m = pool[pl - 1u];
                if (m != pool[tl - 1u] || top + m > U_STACK) return 0u;
                uint layout = pe.x == TK_FN_PTR ? 1u : (pe.x == TK_DYN ? 2u : 0u);
                for (uint k = 0u; k < m; k++) {
                    uint a = pool[pl + k], b = pool[tl + k];
                    if (layout == 0u || slot_is_ty(pool, pl, layout, k)) { sp[top] = a; st[top] = b; top++; }
                    else if (a != b) return 0u;
                }
                break;
            }
            default: return 0u;
        }
    }
    if (top != 0u) return 0u;
    return amb ? 2u : 1u;
}

// Simplified type of a goal's self type (the index key, see index.metal `simp_of`).
inline uint simp_self(device const uint4* ents, device const uint* pool, uint ty) {
    if (ty == 0u || ty == UNSET || (ty & CONST_TAG) != 0u) return 0xFFFFFFFFu;
    uint4 e = ents[ty];
    switch (e.x) {
        case TK_BOOL: return 1u << 24;
        case TK_CHAR: return 2u << 24;
        case TK_STR: return 3u << 24;
        case TK_NEVER: return 4u << 24;
        case TK_INT: return (5u << 24) | e.y;
        case TK_UINT: return (6u << 24) | e.y;
        case TK_FLOAT: return (7u << 24) | e.y;
        case TK_TUPLE: return (8u << 24) | pool[e.y - 1u];
        case TK_ARRAY: return 9u << 24;
        case TK_SLICE: return 10u << 24;
        case TK_PTR_CONST: return 11u << 24;
        case TK_PTR_MUT: return (11u << 24) | 1u;
        case TK_REF: return 12u << 24;
        case TK_REF_MUT: return (12u << 24) | 1u;
        case TK_FN_PTR: return (13u << 24) | (pool[e.y - 1u] - 2u);
        case TK_ADT: return (14u << 24) | (e.y & 0xFFFFFFu);
        case TK_FOREIGN: return (15u << 24) | (e.y & 0xFFFFFFu);
        case TK_DYN: return (16u << 24) | (pool[e.y] & 0xFFFFFFu);
        case TK_FN_DEF: return (17u << 24) | (e.y & 0xFFFFFFu);
        case TK_CLOSURE: return (18u << 24) | (e.y & 0xFFFFFFu);
        default: return 0xFFFFFFFFu;
    }
}

// First position in `tent` (sorted by trait, then simplified type) that is >= (tr, simp).
inline uint tent_lower(device const uint4* tent, uint n, uint tr, uint simp) {
    uint lo = 0u, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        uint4 e = tent[mid];
        if (e.x < tr || (e.x == tr && e.y < simp)) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

// The assoc item `(parent, ns, name)` of an impl or trait, or NONE.
inline uint assoc_find(device const uint4* aent, uint n, uint parent, uint ns, uint name) {
    uint key = (ns << 31) | (name & 0x7FFFFFFFu);
    uint lo = 0u, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        uint4 e = aent[mid];
        if (e.x < parent || (e.x == parent && e.y < key)) lo = mid + 1u; else hi = mid;
    }
    if (lo < n && aent[lo].x == parent && aent[lo].y == key) return aent[lo].z;
    return NONE;
}
