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
    else if (code == OP_PROLOGUE && sub == 0u && op.a < 4096u) sub = (op.a == 0u) ? 3u : 2u;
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

// Store-to-load forwarding kind: 0 none, 1 byte-clean `strb w0`, 2 half-clean `strh w0`, 3 zero-ext `str w0`,
// 4 `str x0`, 5 `str s0`, 6 `str d0`.
inline uint fwd_scale(uint kind) {
    return (kind <= 4u) ? (kind - 1u) : (kind - 3u);
}

inline uint op_prod_kind(device const uint* blob, Op op) {
    if (op.code == OP_CONST) {
        if (op.ty == 0u) return 1u;
        if (op.ty == 1u) return 2u;
        if (op.ty == 2u || op.ty == 5u) return 3u;
        if (op.ty == 3u || op.ty == 6u || op.ty == 7u) return 4u;
        return 0u;
    }
    if (op.code == OP_COPYN || op.code == OP_MEMCPY) return 0u;
    uint id = stencil_id(blob, op);
    return (id == NO_STENCIL) ? 0u : ((blob[blob[3] + 2u * id + 1u] >> 16) & 7u);
}

// Whether `curr` (stencil `curr_id`) can skip its leading `ldr{b,h,w,x,s,d} r0, [sp, #a]` because `prev` just stored
// that exact register and width into slot `prev.d == curr.a` (twin: `Tables::can_forward`).
inline bool can_forward(device const uint* blob, Op prev, Op curr, uint curr_id) {
    if (curr_id == NO_STENCIL) return false;
    uint cons = (blob[blob[3] + 2u * curr_id + 1u] >> 19) & 7u;
    if (cons == 0u) return false;
    uint prod = op_prod_kind(blob, prev);
    if (prod != cons || prev.d != curr.a) return false;
    uint s = fwd_scale(cons);
    return (curr.a & ((1u << s) - 1u)) == 0u && (curr.a >> s) < 4096u;
}

// Zero-word-delta `S_B` forwarding: returns the `mov r1, r0` / `fmov r1, r0` word to emit at `out[0]` (moving `sw[0]`
// to `out[1]` and dropping `sw[1]`) when `prev` just stored `curr.b` into `r0`, else `0` (twin: `Tables::forward_b_mov`).
inline uint forward_b_mov(device const uint* blob, Op prev, Op curr, uint curr_id) {
    if (curr_id == NO_STENCIL) return 0u;
    uint cons_b = (blob[blob[3] + 2u * curr_id + 1u] >> 22) & 7u;
    if (cons_b == 0u) return 0u;
    uint prod = op_prod_kind(blob, prev);
    if (prod != cons_b || prev.d != curr.b || curr.a == curr.b) return 0u;
    uint s = fwd_scale(cons_b);
    if ((curr.b & ((1u << s) - 1u)) != 0u || (curr.b >> s) >= 4096u) return 0u;
    if (cons_b <= 3u) return 0x2A0003E1u;
    if (cons_b == 4u) return 0xAA0003E1u;
    return (cons_b == 5u) ? 0x1E204001u : 0x1E604001u;
}

// Zero-word-delta pointer forwarding into `x9`: replaces leading `ldr x9, [sp, #slot]` with `mov x9, x0`
// (`0xAA0003E9`) when `prev` just stored 64-bit `x0` into `#slot` (twin: `Tables::can_forward_x9`).
inline bool can_forward_x9(device const uint* blob, Op prev, Op curr, uint curr_id) {
    if (curr_id == NO_STENCIL) return false;
    uint cx9 = (blob[blob[3] + 2u * curr_id + 1u] >> 25) & 3u;
    if (cx9 == 0u) return false;
    if (op_prod_kind(blob, prev) != 4u) return false;
    uint slot = (cx9 == 2u) ? curr.d : curr.a;
    return prev.d == slot && (slot & 7u) == 0u && (slot >> 3) < 4096u;
}

// Trailing dead-store elision: whether `curr` can omit its final `str r0, [sp, #d]` because `next` immediately
// consumes `r0` via `can_forward` (and either tears down the frame `ow == 3`, overwrites `[sp, #d]` with >= width,
// or `curr` carries `FLAG_DEAD_D = 0x8000`), OR `curr` carries `FLAG_DEAD_D` and `next` consumes `r0` via
// `forward_b_mov` or `can_forward_x9` without reading `[sp, #d]` elsewhere (twin: `Tables::can_skip_store`).
inline bool can_skip_store(device const uint* blob, Op curr, Op next) {
    if (next.code == OP_CONST || next.code == OP_COPYN || next.code == OP_MEMCPY) return false;
    uint next_id = stencil_id(blob, next);
    if (next_id == NO_STENCIL) return false;
    uint info1 = blob[blob[3] + 2u * next_id + 1u];
    bool dead_d = (curr.flags & 0x8000u) != 0u;
    if (can_forward(blob, curr, next, next_id)) {
        if (dead_d) {
            uint cons_b = (info1 >> 22) & 7u;
            if (cons_b == 0u) return true;
            ulong sz = 1ul << fwd_scale(cons_b);
            ulong nb = ulong(next.b), cd = ulong(curr.d);
            return nb + sz <= cd || nb >= cd + sz;
        }
        uint ow = (info1 >> 27) & 3u;
        if (ow == 0u) return false;
        if (ow == 3u) return true;
        if (next.d != curr.d) return false;
        if (ow == 1u) return true;
        uint cons = (info1 >> 19) & 7u;
        ulong sz = 1ul << fwd_scale(cons);
        ulong nb = ulong(next.b), cd = ulong(curr.d);
        return nb + sz <= cd || nb >= cd + sz;
    }
    if (!dead_d) return false;
    if (forward_b_mov(blob, curr, next, next_id) != 0u) {
        uint cons_b = (info1 >> 22) & 7u;
        ulong sz = 1ul << fwd_scale(cons_b);
        ulong na = ulong(next.a), cd = ulong(curr.d);
        return na + sz <= cd || na >= cd + sz;
    }
    if (can_forward_x9(blob, curr, next, next_id)) {
        uint cx9 = (info1 >> 25) & 3u;
        if (cx9 == 1u) return true;
        ulong cd = ulong(curr.d);
        if (cx9 == 2u) {
            ulong na = ulong(next.a);
            return na + 16ul <= cd || na >= cd + 8ul;
        }
        ulong nb = ulong(next.b);
        return nb + 32ul <= cd || nb >= cd + 8ul;
    }
    return false;
}
