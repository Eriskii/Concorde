// Small helper kernels: a one-threadgroup scan for short arrays, and indirect dispatch planning.

// In-place exclusive scan of data[0 .. ceil(nbuf[0] / div)) by a single threadgroup of 1024 threads; the sum of
// all elements goes to total[0].
kernel void lex_scan_tg(
    device uint* data [[buffer(0)]],
    device const uint* nbuf [[buffer(1)]],
    constant uint& div [[buffer(2)]],
    device uint* total [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint sg_tot[32];
    threadgroup uint blk_tot;
    uint n = (nbuf[0] + div - 1u) / div;
    uint carry = 0u;
    for (uint base = 0u; base < n; base += 1024u) {
        uint i = base + lid;
        uint v = i < n ? data[i] : 0u;
        uint ex = simd_prefix_exclusive_sum(v);
        if (lane == 31u) sg_tot[sg] = ex + v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint x = sg_tot[lane];
            uint e2 = simd_prefix_exclusive_sum(x);
            sg_tot[lane] = e2;
            if (lane == 31u) blk_tot = e2 + x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < n) data[i] = carry + sg_tot[sg] + ex;
        carry += blk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) total[0] = carry;
}

// Clamps the token count to the buffer capacity (flagging the overflow and recording the true count in
// status[3]), then writes the threadgroup counts of the indirect dispatches that follow: args[0..3] for one thread
// per token, args[3..6] for one thread per range of `range` tokens (256 threads per group).
kernel void lex_plan(
    device uint* n_tokens [[buffer(0)]],
    device uint* args [[buffer(1)]],
    constant uint& range [[buffer(2)]],
    device uint* status [[buffer(3)]],
    constant uint& cap [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    if ((status[0] & 4u) != 0u) {
        n_tokens[0] = 0u;
        args[0] = 0u;
        args[1] = 1u;
        args[2] = 1u;
        args[3] = 0u;
        args[4] = 1u;
        args[5] = 1u;
        return;
    }
    uint n = n_tokens[0];
    if (n > cap) {
        status[0] |= 2u;
        status[3] = n;
        n = cap;
        n_tokens[0] = n;
    }
    uint nr = (n + range - 1u) / range;
    args[0] = (n + 255u) / 256u;
    args[1] = 1u;
    args[2] = 1u;
    args[3] = (nr + 255u) / 256u;
    args[4] = 1u;
    args[5] = 1u;
}
