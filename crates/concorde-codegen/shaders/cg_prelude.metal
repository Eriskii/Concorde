// Shared by the measure and emit kernels: op record, stencil table access, constant materialization plan.
#include <metal_stdlib>
using namespace metal;

struct Op {
    uchar code;
    uchar ty;
    ushort flags;
    uint d;
    uint a;
    uint b;
};

constant uint NO_STENCIL = 0xFFFFu;

inline uint blob_lut(device const uint* blob, uint idx) {
    uint v = blob[blob[2] + (idx >> 1)];
    return (idx & 1u) ? (v >> 16) : (v & 0xFFFFu);
}

inline uint stencil_id(device const uint* blob, Op op) {
    uint code = op.code;
    uint sub = op.flags & 7u;
    uint rule = (blob[blob[6] + (code >> 2)] >> ((code & 3u) * 8u)) & 0xFFu;
    if (rule == RULE_B12) sub = (op.b >= 4096u) ? 1u : 0u;
    return blob_lut(blob, ((code * 8u) + op.ty) * 8u + sub);
}

inline uint stencil_words(device const uint* blob, uint id) {
    return (blob[blob[3] + 2u * id] >> 16) & 0xFFu;
}

// Bytes copied by CopyN / Memcpy in 32-byte (q-register pair) and then 8/4/2/1-byte chunks.
inline uint copy_chunks(uint n) {
    return (n >> 5) + ((n >> 3) & 3u) + ((n >> 2) & 1u) + ((n >> 1) & 1u) + (n & 1u);
}

inline ulong const_value(Op op) {
    ulong v = ulong(op.a) | (ulong(op.b) << 32);
    switch (op.ty) {
        case 0: return v & 0xFFul;
        case 1: return v & 0xFFFFul;
        case 2: case 5: return v & 0xFFFFFFFFul;
        default: return v;
    }
}

// Materialization plan: `neg` selects movn, `first` is the chunk emitted by movz/movn, `count` is the number of
// move-wide instructions (the rest are movk).
inline void const_plan(Op op, thread uint& count, thread bool& neg, thread bool& wide) {
    ulong v = const_value(op);
    wide = (op.ty == 3u || op.ty == 6u || op.ty == 7u);
    uint nch = wide ? 4u : 2u;
    uint nz = 0u, nf = 0u;
    for (uint k = 0; k < nch; k++) {
        uint c = uint((v >> (16u * k)) & 0xFFFFul);
        nz += (c != 0u) ? 1u : 0u;
        nf += (c != 0xFFFFu) ? 1u : 0u;
    }
    neg = nf < nz;
    count = max(neg ? nf : nz, 1u);
}

inline uint op_words(device const uint* blob, Op op) {
    if (op.code == OP_CONST) {
        uint count; bool neg, wide;
        const_plan(op, count, neg, wide);
        return count + 1u;
    }
    if (op.code == OP_COPYN || op.code == OP_MEMCPY) {
        return 2u + 2u * copy_chunks(op.b);
    }
    uint id = stencil_id(blob, op);
    return (id == NO_STENCIL) ? 0u : stencil_words(blob, id);
}

// Store-to-load register forwarding: 0 none, 1 `str w0, [sp, #d]` (zero-extended `x0`), 2 `str x0, [sp, #d]`.
inline uint op_prod_kind(device const uint* blob, Op op) {
    if (op.code == OP_CONST) {
        if (op.ty == 2u || op.ty == 5u) return 1u;
        if (op.ty == 3u || op.ty == 6u || op.ty == 7u) return 2u;
        return 0u;
    }
    if (op.code == OP_COPYN || op.code == OP_MEMCPY) return 0u;
    uint id = stencil_id(blob, op);
    return (id == NO_STENCIL) ? 0u : ((blob[blob[3] + 2u * id + 1u] >> 16) & 3u);
}

// Whether `curr` (stencil `curr_id`) can skip its leading `ldr x0/w0, [sp, #a]` because `prev` just stored that exact
// register and width into slot `prev.d == curr.a` (twin: `Tables::can_forward`).
inline bool can_forward(device const uint* blob, Op prev, Op curr, uint curr_id) {
    if (curr_id == NO_STENCIL) return false;
    uint cons = (blob[blob[3] + 2u * curr_id + 1u] >> 18) & 3u;
    if (cons == 0u) return false;
    uint prod = op_prod_kind(blob, prev);
    if (prod != cons || prev.d != curr.a) return false;
    uint s = cons + 1u;
    return (curr.a & ((1u << s) - 1u)) == 0u && (curr.a >> s) < 4096u;
}
