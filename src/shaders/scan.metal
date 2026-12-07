// Hardware-SIMD parallel prefix scans for u32 addition and 16-state associative DFA composition.

// Exclusive prefix sum of `n` u32 elements, 1024 elements per threadgroup (256 threads x 4 items).
// Writes block-local exclusive scan to `out` and each block's total sum to `block_sums[tg_id]`.
kernel void scan_u32_blocks(
    device const uint* in_data    [[buffer(0)]],
    device uint*       out_data   [[buffer(1)]],
    device uint*       block_sums [[buffer(2)]],
    constant uint&     n          [[buffer(3)]],
    uint lid      [[thread_index_in_threadgroup]],
    uint tg_id    [[threadgroup_position_in_grid]],
    uint lane     [[thread_index_in_simdgroup]],
    uint sg_id    [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]]
) {
    threadgroup uint sg_totals[32];

    uint base = tg_id * SCAN_U32_BLOCK_ITEMS + lid * 4;
    uint v0 = (base + 0 < n) ? in_data[base + 0] : 0u;
    uint v1 = (base + 1 < n) ? in_data[base + 1] : 0u;
    uint v2 = (base + 2 < n) ? in_data[base + 2] : 0u;
    uint v3 = (base + 3 < n) ? in_data[base + 3] : 0u;

    uint t_sum = v0 + v1 + v2 + v3;
    uint simd_exc = simd_prefix_exclusive_sum(t_sum);
    uint simd_tot = simd_sum(t_sum);

    if (lane == 0) {
        sg_totals[sg_id] = simd_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        uint x = (lane < sg_count) ? sg_totals[lane] : 0u;
        uint sg_exc = simd_prefix_exclusive_sum(x);
        uint blk_tot = simd_sum(x);
        if (lane < sg_count) {
            sg_totals[lane] = sg_exc;
        }
        if (lane == 0) {
            block_sums[tg_id] = blk_tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off = sg_totals[sg_id] + simd_exc;
    if (base + 0 < n) out_data[base + 0] = off;
    if (base + 1 < n) out_data[base + 1] = off + v0;
    if (base + 2 < n) out_data[base + 2] = off + v0 + v1;
    if (base + 3 < n) out_data[base + 3] = off + v0 + v1 + v2;
}

// Adds scanned block offsets back into each 1024-element block.
kernel void scan_u32_add_offsets(
    device uint*       data          [[buffer(0)]],
    device const uint* block_offsets [[buffer(1)]],
    constant uint&     n             [[buffer(2)]],
    uint lid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint add = block_offsets[tg_id];
    if (add == 0u) return;
    uint base = tg_id * SCAN_U32_BLOCK_ITEMS + lid * 4;
    if (base + 0 < n) data[base + 0] += add;
    if (base + 1 < n) data[base + 1] += add;
    if (base + 2 < n) data[base + 2] += add;
    if (base + 3 < n) data[base + 3] += add;
}

// Exclusive associative prefix scan of 16-state DFA transition maps (256 elements per threadgroup).
kernel void scan_dfa_blocks(
    device const ulong* in_dfa       [[buffer(0)]],
    device ulong*       out_dfa      [[buffer(1)]],
    device ulong*       block_totals [[buffer(2)]],
    constant uint&      n            [[buffer(3)]],
    uint lid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    threadgroup ulong sh[SCAN_TG_SIZE];

    uint gid = tg_id * SCAN_TG_SIZE + lid;
    sh[lid] = (gid < n) ? in_dfa[gid] : DFA_IDENTITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hillis-Steele inclusive scan across 256 elements (8 steps).
    for (uint offset = 1; offset < SCAN_TG_SIZE; offset <<= 1) {
        ulong prev = (lid >= offset) ? sh[lid - offset] : DFA_IDENTITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid >= offset) {
            sh[lid] = compose_dfa16(prev, sh[lid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == SCAN_TG_SIZE - 1) {
        block_totals[tg_id] = sh[lid];
    }

    // Shift right by 1 to produce exclusive prefix composition.
    ulong exc = (lid == 0) ? DFA_IDENTITY : sh[lid - 1];
    if (gid < n) {
        out_dfa[gid] = exc;
    }
}

// Applies scanned block prefix compositions to each 256-element block.
kernel void scan_dfa_apply_offsets(
    device ulong*       data          [[buffer(0)]],
    device const ulong* block_offsets [[buffer(1)]],
    constant uint&      n             [[buffer(2)]],
    uint lid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint gid = tg_id * SCAN_TG_SIZE + lid;
    if (gid >= n) return;
    ulong prefix = block_offsets[tg_id];
    if (prefix == DFA_IDENTITY) return;
    data[gid] = compose_dfa16(prefix, data[gid]);
}
