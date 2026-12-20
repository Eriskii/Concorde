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

// Fuel: every loop that walks the arena or the tables counts its steps against a budget (`FUEL_*`, from
// `consts::fuel`) and, when it runs out, sets OVF_FUEL in the thread's `ovf` bits; the kernel reports it in a status
// word. Binary searches run at most 40 steps (more than any 32-bit range needs).
#define BIN_STEPS 40u

// Fuel in time (docs/GPU-SAFETY.md, `GpuFuel` of FUEL_MSL, `consts::cap`): every looping kernel gives each thread one
// `GpuFuel` with its cap (`RCAP`, the steps it may take in all its loops together) and the command buffer's pool, from
// which it prepays in runs doubling up to RES_CHUNK (no free steps: all threads of the buffer take at most the pool).
// Every step of every loop the thread runs, in the kernel or a helper, binary searches included, takes one on top of
// the loop's own budget (`rtake`); loops with a small constant bound (a path's 16 segment words, the lookup's glob
// stack of 8, the 19 primitive names, ...) are part of the step that runs them. `RFuel` carries it with the OVF_*
// bits the helpers report through. A thread that runs out empties the pool; the threads that run after that still run,
// with no fuel: every loop ends at its first step as if its budget were spent, so every thread writes its outputs (in
// range, as a spent budget leaves them) and no later kernel reads a slot nobody wrote. The host redoes or fails the
// stage.
struct RFuel {
    uint bits;
    GpuFuel g;
};

inline RFuel rfuel(device atomic_uint* pool, uint cap) {
    RFuel f;
    f.bits = 0u;
    f.g = fuel_begin_chunk(pool, cap, 0u, RES_CHUNK);
    return f;
}

// Out-of-line functions (`__attribute__((noinline))`, which keep the libraries small) never write through a `thread`
// pointer or reference into their caller's memory: on this GPU such a call makes values come back wrong now and then
// (a word loaded from device memory reads 0, or one of its 16-bit halves does), depending on timing
// (docs/GPU-SAFETY.md, "Out-of-line calls"; `concorde-gpu/tests/call_conv.rs`, which also checks every shader source
// for it). Their inputs come by value or by `thread const` reference, their outputs (the thread's fuel included) go
// back in the small struct they return; each has an inline wrapper with the old signature that copies the fuel in and
// out. What writes the caller's own state (the lookup cache of `resolve_words`, the segment words of `node_words`)
// stays inline.

// The rest of `rtake`, out of line (the refill from the pool, running out): every loop of the resolver inlines only
// the common step, which keeps the libraries small.
struct RTake {
    RFuel o;
    bool ok;
};

__attribute__((noinline)) RTake rtake_slow(RFuel o, bool spent) {
    RTake r;
    r.o = o;
    r.ok = true;
    if (spent || !fuel_refill(r.o.g)) { r.o.bits |= OVF_FUEL; r.ok = false; }
    return r;
}

// One more loop step: false, with OVF_FUEL, when the loop's own budget is spent (`spent`) or the thread's fuel is.
// `fuel_take`, with its common step inline.
__attribute__((always_inline)) inline bool rtake(thread RFuel& o, bool spent) {
    if (!spent && o.g.run != 0u) {
        o.g.run--;
        return true;
    }
    RTake r = rtake_slow(o, spent);
    o = r.o;
    return r.ok;
}

// True unless the node or one of its ancestors is stripped (`dead` is per node, nonzero = stripped).
__attribute__((always_inline)) inline bool node_alive(device const uint* dead, device const uint* parent, uint i, uint has_dead, thread RFuel& ovf) {
    if (has_dead == 0u) return true;
    uint n = i;
    for (uint f = 0u;; f++) {
        if (!rtake(ovf, f >= FUEL_UP)) return false;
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
__attribute__((always_inline)) inline uint lower_bound_u32(device const uint* a, uint n, uint key, thread RFuel& ovf) {
    uint lo = 0, hi = n;
    for (uint f = 0u; f < BIN_STEPS && lo < hi; f++) {
        if (!rtake(ovf, false)) break;
        uint mid = (lo + hi) >> 1;
        if (a[mid] < key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// Number of elements of the ascending `a[0..n)` that are <= key.
__attribute__((always_inline)) inline uint upper_bound_u32(device const uint* a, uint n, uint key, thread RFuel& ovf) {
    uint lo = 0, hi = n;
    for (uint f = 0u; f < BIN_STEPS && lo < hi; f++) {
        if (!rtake(ovf, false)) break;
        uint mid = (lo + hi) >> 1;
        if (a[mid] <= key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

inline uint load_u32(device atomic_uint* p) { return atomic_load_explicit(p, memory_order_relaxed); }

inline uint res_make(uint cls, uint payload) { return (cls << RES_SHIFT) | payload; }
inline uint res_class(uint r) { return r >> RES_SHIFT; }
inline uint res_payload(uint r) { return r & RES_MASK; }

