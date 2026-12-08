// Stage 1: code size (in 32-bit words) of every op.
kernel void cg_measure(
    device const Op*   ops    [[buffer(0)]],
    device const uint* blob   [[buffer(1)]],
    device uint*       sizes  [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]],
    constant uint&     n_ops  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_ops) return;
    Op op = ops[gid];
    uint w = op_words(blob, op);
    bool special = op.code == OP_CONST || op.code == OP_COPYN || op.code == OP_MEMCPY;
    if (!special && stencil_id(blob, op) == NO_STENCIL) {
        atomic_fetch_max_explicit(&status[0], gid + 1u, memory_order_relaxed);
    }
    sizes[gid] = w;
}
