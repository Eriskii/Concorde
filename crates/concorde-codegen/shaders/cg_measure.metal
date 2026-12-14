// Stage 1: code size (in 32-bit words) of every op.
kernel void cg_measure(
    device const Op*    ops     [[buffer(0)]],
    device const uint*  blob    [[buffer(1)]],
    device uint*        sizes   [[buffer(2)]],
    device atomic_uint* status  [[buffer(3)]],
    constant uint2&     dims    [[buffer(4)]],   // x = n_ops, y = flags (bit 0: strip, bit 1: far_calls)
    device const uint*  op_live [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dims.x) return;
    if ((dims.y & 1u) != 0u && ((op_live[gid >> 5] >> (gid & 31u)) & 1u) == 0u) {
        sizes[gid] = 0u;
        return;
    }
    Op op = ops[gid];
    if ((dims.y & 2u) != 0u && (op.code == OP_CALL || op.code == OP_TAILCALL) && (op.flags & 7u) == 0u) {
        op.flags |= 1u;
    }
    uint w = op_words(blob, op);
    bool special = op.code == OP_CONST || op.code == OP_COPYN || op.code == OP_MEMCPY;
    if (!special && stencil_id(blob, op) == NO_STENCIL) {
        atomic_fetch_max_explicit(&status[0], gid + 1u, memory_order_relaxed);
    }
    sizes[gid] = w;
}
