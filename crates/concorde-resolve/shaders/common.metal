// Helpers shared by every concorde-resolve library. The generated header (`consts::msl_header`) comes first.
//
// Conventions. Kernels that work through a list take its length at buffer(30), bound to a slot of the `counts`
// buffer (so the length may be written by an earlier dispatch of the same batch), and are dispatched with the
// indirect arguments the `res_plan` kernel computed from the same slot. Threadgroups are 256 threads.

#define TG 256u
#define BUF_N 30

inline uint kind_of(uint head) { return head & 0xFFFFu; }
inline uint flags_of(uint head) { return head >> 16; }

// Item-level nodes the resolver collects (the `inode` list): everything that defines a name, an import, or a
// scope. A USE_TREE is listed only if it is a leaf (no group).
inline bool is_item_node(uint head) {
    switch (kind_of(head)) {
        case K_FILE: case K_MOD: case K_EXTERN_CRATE: case K_FN: case K_STRUCT: case K_UNION: case K_ENUM:
        case K_TRAIT: case K_IMPL: case K_TYPE_ALIAS: case K_CONST: case K_STATIC: case K_EXTERN_BLOCK:
        case K_MACRO_RULES: case K_MACRO2: case K_VARIANT: case K_FIELD: case K_TYPE_PARAM: case K_CONST_PARAM:
            return true;
        case K_USE_TREE:
            return (flags_of(head) & A_F_GROUP) == 0u;
        default:
            return false;
    }
}

inline bool is_path_node(uint head) {
    uint k = kind_of(head);
    return k == K_TY_PATH || k == K_TRAIT_BOUND;
}

// True unless the node or one of its ancestors is stripped (`dead` is per node, nonzero = stripped).
inline bool node_alive(device const uint* dead, device const uint* parent, uint i, uint has_dead) {
    if (has_dead == 0u) return true;
    uint n = i;
    while (true) {
        if (dead[n] != 0u) return false;
        uint p = parent[n];
        if (p == NONE) return true;
        n = p;
    }
}

// Kinds that become defs (they get a DefId). FILE only counts for crate roots (checked by the caller).
inline bool is_def_kind(uint k) {
    switch (k) {
        case K_MOD: case K_EXTERN_CRATE: case K_FN: case K_STRUCT: case K_UNION: case K_ENUM: case K_TRAIT:
        case K_IMPL: case K_TYPE_ALIAS: case K_CONST: case K_STATIC: case K_EXTERN_BLOCK: case K_MACRO_RULES:
        case K_MACRO2: case K_VARIANT: case K_FIELD: case K_TYPE_PARAM: case K_CONST_PARAM:
            return true;
        default:
            return false;
    }
}

// Index of `key` in the sorted array `a[0..n)`: the first element >= key.
inline uint lower_bound_u32(device const uint* a, uint n, uint key) {
    uint lo = 0, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (a[mid] < key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// Number of elements of the ascending `a[0..n)` that are <= key.
inline uint upper_bound_u32(device const uint* a, uint n, uint key) {
    uint lo = 0, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (a[mid] <= key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

inline uint res_make(uint cls, uint payload) { return (cls << RES_SHIFT) | payload; }
inline uint res_class(uint r) { return r >> RES_SHIFT; }
inline uint res_payload(uint r) { return r & RES_MASK; }

